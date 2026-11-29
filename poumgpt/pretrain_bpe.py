import argparse
import os
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .appareil import choisir_appareil
from .gpt_bpe import GPTBPE, nombre_parametres


RACINE_PROJET = Path(__file__).resolve().parent.parent
CORPUS_PAR_DEFAUT = RACINE_PROJET / "data" / "corpus_100m.txt"
TOKENIZER_PAR_DEFAUT = RACINE_PROJET / "data" / "tokenizer_bpe.json"
CHECKPOINT_PAR_DEFAUT = RACINE_PROJET / "checkpoints" / "gpt_bpe.pth"
CONFIGURATION_DEFAUT = {
    "contexte": 256,
    "largeur": 256,
    "tetes": 4,
    "blocs": 4,
    "dropout": 0.1,
}


def estimer_memoire_entrainement(parametres: int) -> float:
    """Estimation grossière des poids, gradients et états AdamW en FP32."""
    return parametres * 16 / (1024**3)


def estimer_parametres(configuration: dict[str, int | float]) -> int:
    """Compte les paramètres GPTBPE sans créer les gros tenseurs du modèle."""
    largeur = configuration["largeur"]
    return (
        configuration["vocabulaire"] * largeur
        + configuration["contexte"] * largeur
        + configuration["blocs"] * (12 * largeur**2 + 13 * largeur)
        + 2 * largeur
    )


def creer_tokenizer(fichier_corpus: Path, fichier_tokenizer: Path, taille_vocabulaire: int):
    fichier_tokenizer.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    entraineur = trainers.BpeTrainer(
        vocab_size=taille_vocabulaire,
        min_frequency=2,
        special_tokens=["[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print("Entraînement du tokenizer BPE à partir du corpus...")
    tokenizer.train([str(fichier_corpus)], entraineur)
    tokenizer.save(str(fichier_tokenizer))
    print("Taille réelle du vocabulaire :", tokenizer.get_vocab_size())
    return tokenizer


def creer_lot(donnees: torch.Tensor, taille_lot: int, contexte: int, appareil: str):
    appareil_donnees = donnees.device
    debuts = torch.randint(
        0,
        len(donnees) - contexte - 1,
        (taille_lot,),
        device=appareil_donnees,
    )
    positions = debuts[:, None] + torch.arange(
        contexte + 1,
        device=appareil_donnees,
    )
    fenetres = torch.index_select(donnees, 0, positions.reshape(-1)).view(
        taille_lot,
        contexte + 1,
    )
    # Le corpus est stocké en int32 ; nn.Embedding reçoit des indices int64.
    return (
        fenetres[:, :-1].to(device=appareil, dtype=torch.long),
        fenetres[:, 1:].to(device=appareil, dtype=torch.long),
    )


@torch.no_grad()
def mesurer_perte(modele, donnees_train, donnees_validation, taille_lot, contexte, appareil):
    modele.eval()
    resultats = {}
    for nom, donnees in (("train", donnees_train), ("validation", donnees_validation)):
        pertes = []
        for _ in range(12):
            x, y = creer_lot(donnees, taille_lot, contexte, appareil)
            _, perte = modele(x, y)
            pertes.append(perte.item())
        resultats[nom] = sum(pertes) / len(pertes)
    modele.train()
    return resultats


def generer_exemple(modele, tokenizer, appareil, contexte, nombre_tokens=100):
    prefixe = tokenizer.encode("Il était une fois").ids
    if not prefixe:
        prefixe = [tokenizer.token_to_id("[BOS]")]
    ids = torch.tensor([prefixe], dtype=torch.long, device=appareil)
    modele.eval()
    with torch.no_grad():
        for _ in range(nombre_tokens):
            logits, _ = modele(ids[:, -contexte:])
            probabilites = torch.softmax(logits[0, -1].float() / 0.8, dim=-1)
            prochain = torch.multinomial(probabilites, num_samples=1).view(1, 1)
            ids = torch.cat((ids, prochain), dim=1)
    modele.train()
    return tokenizer.decode(ids[0].tolist())


def sauvegarder(modele, optimiseur, configuration, etape, chemin):
    temporaire = chemin.with_suffix(".pth.tmp")
    torch.save(
        {
            "model_state_dict": modele.state_dict(),
            "optimizer_state_dict": optimiseur.state_dict(),
            "configuration": configuration,
            "etape": etape,
        },
        temporaire,
    )
    os.replace(temporaire, chemin)


def main():
    analyseur = argparse.ArgumentParser(
        description="Préentraîne un petit GPT BPE depuis une initialisation aléatoire."
    )
    analyseur.add_argument("--corpus", type=Path, default=CORPUS_PAR_DEFAUT)
    analyseur.add_argument("--tokenizer", type=Path, default=TOKENIZER_PAR_DEFAUT)
    analyseur.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PAR_DEFAUT)
    analyseur.add_argument("--taille-vocabulaire", type=int, default=8000)
    analyseur.add_argument("--etapes", type=int, default=5000)
    analyseur.add_argument("--taille-lot", type=int, default=16)
    analyseur.add_argument("--taux-apprentissage", type=float, default=0.0003)
    analyseur.add_argument("--largeur", type=int, default=CONFIGURATION_DEFAUT["largeur"])
    analyseur.add_argument("--blocs", type=int, default=CONFIGURATION_DEFAUT["blocs"])
    analyseur.add_argument("--tetes", type=int, default=CONFIGURATION_DEFAUT["tetes"])
    analyseur.add_argument("--contexte", type=int, default=CONFIGURATION_DEFAUT["contexte"])
    analyseur.add_argument(
        "--estimation-seule",
        action="store_true",
        help="estime paramètres et mémoire sans charger le corpus ni créer le modèle",
    )
    analyseur.add_argument(
        "--recommencer",
        action="store_true",
        help="réentraîne le tokenizer et initialise tous les poids au hasard",
    )
    arguments = analyseur.parse_args()

    if arguments.estimation_seule:
        if arguments.tokenizer.exists() and not arguments.recommencer:
            taille_vocabulaire = Tokenizer.from_file(str(arguments.tokenizer)).get_vocab_size()
        else:
            taille_vocabulaire = arguments.taille_vocabulaire
        configuration_estimee = {
            **CONFIGURATION_DEFAUT,
            "largeur": arguments.largeur,
            "blocs": arguments.blocs,
            "tetes": arguments.tetes,
            "contexte": arguments.contexte,
            "vocabulaire": taille_vocabulaire,
        }
        if configuration_estimee["tetes"] <= 0:
            raise ValueError("--tetes doit être supérieur à zéro.")
        if configuration_estimee["largeur"] <= 0 or configuration_estimee["blocs"] <= 0:
            raise ValueError("--largeur et --blocs doivent être supérieurs à zéro.")
        if configuration_estimee["contexte"] <= 0:
            raise ValueError("--contexte doit être supérieur à zéro.")
        if configuration_estimee["largeur"] % configuration_estimee["tetes"]:
            raise ValueError("--largeur doit être divisible par --tetes.")
        parametres_estimes = estimer_parametres(configuration_estimee)
        print("Configuration :", configuration_estimee)
        print("Paramètres entraînables estimés :", f"{parametres_estimes:,}")
        print(
            "Mémoire minimale approximative en FP32 (poids + gradients + AdamW) : "
            f"{estimer_memoire_entrainement(parametres_estimes):.1f} Gio"
        )
        print("Les activations et les tampons GPU s'ajoutent à cette estimation.")
        return

    if not arguments.corpus.is_file():
        raise FileNotFoundError(
            f"Corpus absent : {arguments.corpus}. "
            "Extrais-le avec `python -m poumgpt.extraire --max-caracteres 100000000 --sortie data/corpus_100m.txt`."
        )

    if arguments.recommencer or not arguments.tokenizer.exists():
        tokenizer = creer_tokenizer(
            arguments.corpus,
            arguments.tokenizer,
            arguments.taille_vocabulaire,
        )
    else:
        tokenizer = Tokenizer.from_file(str(arguments.tokenizer))
        print("Tokenizer BPE rechargé depuis", arguments.tokenizer)

    print("Encodage du corpus en tokens BPE...")
    texte = arguments.corpus.read_text(encoding="utf-8")
    identifiants = tokenizer.encode(texte).ids
    nombre_tokens = len(identifiants)
    if len(identifiants) < arguments.contexte * 2:
        raise ValueError("Le corpus doit contenir au moins deux fenêtres de contexte.")

    appareil = choisir_appareil()
    limite_train = int(nombre_tokens * 0.98)
    # Le vocabulaire (8 000 éléments) tient largement dans int32 : moitié
    # moins de mémoire que le stockage int64, puis conversion des seuls lots.
    donnees = torch.tensor(identifiants, dtype=torch.int32)
    del identifiants, texte

    # Sur Apple Silicon, les identifiants restent en mémoire unifiée côté MPS.
    # Sur CUDA, on garde le corpus en RAM CPU et ne transfère que chaque mini-lot.
    if appareil == "mps":
        donnees = donnees.to(appareil)
    donnees_train = donnees[:limite_train]
    donnees_validation = donnees[limite_train:]
    del donnees

    print(f"Tokens BPE : {nombre_tokens:,}")
    print(f"Entraînement : {len(donnees_train):,} tokens ; validation : {len(donnees_validation):,} tokens")
    taille_donnees_mio = (
        (donnees_train.numel() + donnees_validation.numel())
        * donnees_train.element_size()
        / (1024**2)
    )
    print(
        f"Identifiants en mémoire sur {donnees_train.device} : "
        f"{taille_donnees_mio:.1f} Mio"
    )
    print("Appareil :", appareil)
    configuration = {
        **CONFIGURATION_DEFAUT,
        "largeur": arguments.largeur,
        "blocs": arguments.blocs,
        "tetes": arguments.tetes,
        "contexte": arguments.contexte,
        "vocabulaire": tokenizer.get_vocab_size(),
    }
    if configuration["tetes"] <= 0:
        raise ValueError("--tetes doit être supérieur à zéro.")
    if configuration["largeur"] <= 0 or configuration["blocs"] <= 0:
        raise ValueError("--largeur et --blocs doivent être supérieurs à zéro.")
    if configuration["contexte"] <= 0:
        raise ValueError("--contexte doit être supérieur à zéro.")
    if configuration["largeur"] % configuration["tetes"]:
        raise ValueError("--largeur doit être divisible par --tetes.")
    modele = GPTBPE(**configuration).to(appareil)
    total_parametres = nombre_parametres(modele)
    print("Paramètres entraînables :", f"{total_parametres:,}")
    print(
        "Mémoire minimale approximative pour poids, gradients et états AdamW : "
        f"{estimer_memoire_entrainement(total_parametres):.1f} Gio"
    )

    optimiseur = torch.optim.AdamW(
        modele.parameters(),
        lr=arguments.taux_apprentissage,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    etape_depart = 0

    if arguments.checkpoint.exists() and not arguments.recommencer:
        sauvegarde = torch.load(
            arguments.checkpoint,
            map_location=appareil,
            weights_only=False,
        )
        if sauvegarde["configuration"] != configuration:
            raise ValueError(
                "La configuration du checkpoint ne correspond pas à celle du modèle. "
                "Utilise --recommencer ou un autre chemin --checkpoint."
            )
        modele.load_state_dict(sauvegarde["model_state_dict"])
        optimiseur.load_state_dict(sauvegarde["optimizer_state_dict"])
        for groupe in optimiseur.param_groups:
            groupe["lr"] = arguments.taux_apprentissage
        etape_depart = sauvegarde["etape"]
        print(f"Reprise du préentraînement à l'étape {etape_depart:,}.")
    else:
        print("Préentraînement depuis zéro : tous les poids sont initialisés au hasard.")

    arguments.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    debut = time.time()
    pertes = mesurer_perte(
        modele,
        donnees_train,
        donnees_validation,
        arguments.taille_lot,
        configuration["contexte"],
        appareil,
    )
    print(
        f"Avant apprentissage — perte train : {pertes['train']:.3f} ; "
        f"validation : {pertes['validation']:.3f}"
    )

    for etape in range(etape_depart, etape_depart + arguments.etapes):
        x, y = creer_lot(
            donnees_train,
            arguments.taille_lot,
            configuration["contexte"],
            appareil,
        )
        _, perte = modele(x, y)
        optimiseur.zero_grad(set_to_none=True)
        perte.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optimiseur.step()

        if (etape + 1) % 250 == 0 or etape == etape_depart + arguments.etapes - 1:
            pertes = mesurer_perte(
                modele,
                donnees_train,
                donnees_validation,
                arguments.taille_lot,
                configuration["contexte"],
                appareil,
            )
            ecoule = time.time() - debut
            print(
                f"Étape {etape + 1:,} — perte train : {pertes['train']:.3f} ; "
                f"validation : {pertes['validation']:.3f} ; durée : {ecoule:.0f} s"
            )
            sauvegarder(modele, optimiseur, configuration, etape + 1, arguments.checkpoint)

    print("Checkpoint sauvegardé dans", arguments.checkpoint)
    print("Exemple généré :")
    print(generer_exemple(modele, tokenizer, appareil, configuration["contexte"]))


if __name__ == "__main__":
    main()
