"""Compare le fine-tuning dialogue standard avec un objectif latent JEPA."""

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from .appareil import choisir_appareil
from .gpt_bpe import GPTBPE, nombre_parametres


RACINE = Path(__file__).resolve().parent.parent
METHODE_SPLIT = "sha256-conversation-prefix-mod-100-v1"


def lire_blocs_corpus(chemin: Path):
    """Lit les conversations sans confondre les paragraphes et leurs frontières."""
    chemin_meta = chemin.with_suffix(chemin.suffix + ".metadata.jsonl")
    if not chemin_meta.is_file():
        # Compatibilité avec les anciens corpus, dont les frontières sont ambiguës.
        return chemin.read_text(encoding="utf-8").split("\n\n")

    texte = chemin.read_bytes().decode("utf-8")
    metadonnees = [
        json.loads(ligne)
        for ligne in chemin_meta.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]
    blocs = []
    position = 0
    for index, meta in enumerate(metadonnees):
        longueur = meta.get("caracteres")
        if not isinstance(longueur, int) or longueur < 0:
            raise ValueError(f"Longueur invalide dans {chemin_meta}, entrée {index}.")
        bloc_brut = texte[position:position + longueur]
        if len(bloc_brut) != longueur:
            raise ValueError(f"Le corpus est plus court que ses métadonnées à l'entrée {index}.")
        position += longueur
        empreinte = hashlib.sha256(bloc_brut.strip().encode("utf-8")).hexdigest()
        if empreinte != meta.get("conversation_sha256"):
            raise ValueError(f"Empreinte incohérente dans {chemin_meta}, entrée {index}.")
        blocs.append(bloc_brut.replace("\r\n", "\n").replace("\r", "\n"))

    if position != len(texte):
        raise ValueError(
            f"Le corpus contient {len(texte) - position} caractères sans métadonnées."
        )
    return blocs


def lire_paires(chemin: Path) -> list[tuple[str, str, str]]:
    """Lit les tours et garde l'identifiant du dialogue pour éviter les fuites."""
    paires = []
    blocs = lire_blocs_corpus(chemin)
    roles = ("system:", "user:", "assistant:")

    for bloc in blocs:
        bloc_nettoye = bloc.strip()
        if not bloc_nettoye:
            continue
        # Identifiant stable fondé sur le contenu : agrandir le corpus ou
        # changer la graine d'entraînement ne déplace pas cette conversation.
        identifiant = hashlib.sha256(bloc_nettoye.encode("utf-8")).hexdigest()
        messages = []
        role = None
        contenu = []

        def terminer_message():
            if role and "".join(contenu).strip():
                messages.append((role, "\n".join(contenu).strip()))

        for ligne in bloc.splitlines():
            role_trouve = next((r for r in roles if ligne.startswith(r)), None)
            if role_trouve:
                terminer_message()
                role = role_trouve[:-1]
                contenu = [ligne[len(role_trouve):].strip()]
            elif role:
                contenu.append(ligne)
        terminer_message()

        historique = []
        for role_message, contenu_message in messages:
            if role_message == "assistant" and any(r == "user" for r, _ in historique):
                prompt = "\n".join(f"{r}: {t}" for r, t in historique) + "\nassistant:"
                paires.append((prompt, contenu_message, identifiant))
            historique.append((role_message, contenu_message))

    if len(paires) < 20:
        raise ValueError(f"Seulement {len(paires)} paires valides dans {chemin}.")
    return paires


def repartir_conversations(exemples):
    """Découpe les conversations en train/validation/test de façon stable."""
    identifiants = sorted({exemple[5] for exemple in exemples})
    groupes = {"entrainement": set(), "validation": set(), "test": set()}
    for identifiant in identifiants:
        seau = int(identifiant[:8], 16) % 100
        nom = "entrainement" if seau < 80 else "validation" if seau < 90 else "test"
        groupes[nom].add(identifiant)
    indices = {
        nom: [i for i, exemple in enumerate(exemples) if exemple[5] in ids]
        for nom, ids in groupes.items()
    }
    if any(not indices[nom] for nom in indices):
        raise ValueError("Le corpus ne fournit pas assez de conversations pour les trois partitions.")
    return indices, groupes


def empreinte_sha256(chemin: Path) -> str:
    empreinte = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1024 * 1024), b""):
            empreinte.update(bloc)
    return empreinte.hexdigest()


def encoder_paires(paires, tokenizer, contexte, bos, eos):
    """Prépare réponse à générer, question à encoder et cible latente."""
    exemples = []
    for prompt_texte, reponse, identifiant_conversation in paires:
        prompt = tokenizer.encode(prompt_texte).ids
        texte_reponse = tokenizer.encode(" " + reponse).ids
        cible = tokenizer.encode("assistant: " + reponse).ids
        if not prompt or not texte_reponse or not cible:
            continue

        # Garder une place minimale pour la question et pour EOS.
        longueur_reponse = min(len(texte_reponse), max(8, contexte // 2))
        texte_reponse = texte_reponse[:longueur_reponse]
        cible = cible[: max(1, contexte - 1)]
        place_prompt = max(1, contexte - len(texte_reponse) - 2)
        prompt = prompt[-place_prompt:]

        sequence = [bos] + prompt + texte_reponse + [eos]
        entree = sequence[:-1]
        etiquettes = sequence[1:]
        debut_reponse = len(prompt)  # position dont la cible est le premier token-réponse
        etiquettes[:debut_reponse] = [-100] * debut_reponse

        question_ids = ([bos] + prompt)[:contexte]
        cible_ids = ([bos] + cible)[:contexte]
        exemples.append((entree, etiquettes, question_ids, cible_ids,
                         prompt_texte, identifiant_conversation))
    if len(exemples) < 20:
        raise ValueError("Trop peu de paires restent après la tokenisation.")
    return exemples


def remplir(sequences, remplissage, appareil):
    longueurs = torch.tensor([len(s) for s in sequences], device=appareil)
    maximum = int(longueurs.max().item())
    lot = torch.full((len(sequences), maximum), remplissage, dtype=torch.long, device=appareil)
    for i, sequence in enumerate(sequences):
        lot[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=appareil)
    return lot, longueurs


def creer_lot(exemples, indices, pad, appareil):
    selection = [exemples[i] for i in indices]
    x, _ = remplir([e[0] for e in selection], pad, appareil)
    y, _ = remplir([e[1] for e in selection], -100, appareil)
    questions, longueurs_questions = remplir([e[2] for e in selection], pad, appareil)
    cibles, longueurs_cibles = remplir([e[3] for e in selection], pad, appareil)
    return x, y, questions, longueurs_questions, cibles, longueurs_cibles


class PredicteurLatent(nn.Module):
    """Petit prédicteur qui transforme le résumé de la question en cible latente."""

    def __init__(self, largeur):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.LayerNorm(largeur),
            nn.Linear(largeur, largeur),
            nn.GELU(),
            nn.Linear(largeur, largeur),
        )

    def forward(self, x):
        return self.reseau(x)


def representation(modele, ids, longueurs):
    _, _, etats = modele(ids, retourner_etats=True)
    indices = torch.arange(ids.size(0), device=ids.device)
    return etats[indices, longueurs - 1]


def calculer_pertes(modele, professeur, predicteur, exemples, indices, pad,
                    taille_lot, appareil, objectif, poids_jepa):
    modele.eval()
    if professeur is not None:
        professeur.eval()
    predicteur.eval()
    pertes_lm, pertes_jepa = [], []
    with torch.no_grad():
        for debut in range(0, len(indices), taille_lot):
            selection = indices[debut:debut + taille_lot]
            x, y, q, qlen, a, alen = creer_lot(exemples, selection, pad, appareil)
            logits, _ = modele(x)
            perte_lm = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
            )
            pertes_lm.append(perte_lm.item())
            if objectif == "jepa":
                pred = predicteur(representation(modele, q, qlen))
                cible = representation(professeur, a, alen)
                perte_jepa = (1 - F.cosine_similarity(pred.float(), cible.float(), dim=-1)).mean()
                pertes_jepa.append(perte_jepa.item())
    modele.train()
    predicteur.train()
    return sum(pertes_lm) / max(1, len(pertes_lm)), (
        sum(pertes_jepa) / len(pertes_jepa) if pertes_jepa else 0.0
    )


def sauvegarder(chemin, modele, optimiseur, professeur, predicteur,
                configuration, objectif, etape, metadonnees=None):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".tmp")
    torch.save({
        "model_state_dict": modele.state_dict(),
        "optimizer_state_dict": optimiseur.state_dict(),
        "teacher_state_dict": professeur.state_dict() if professeur else None,
        "predictor_state_dict": predicteur.state_dict(),
        "configuration": configuration,
        "objectif": objectif,
        "etape": etape,
        **(metadonnees or {}),
    }, temporaire)
    temporaire.replace(chemin)


def generer(modele, tokenizer, prompt, appareil, contexte, eos, maximum=80):
    bos = tokenizer.token_to_id("[BOS]")
    maximum = min(maximum, max(1, contexte - 2))
    # Garder une fenêtre initiale proche de celle vue en fine-tuning : les
    # réponses d'entraînement sont plafonnées à la moitié du contexte.
    place_reponse = max(maximum, contexte // 2)
    place_prompt = max(1, contexte - place_reponse - 1)
    ids = [bos] + tokenizer.encode(prompt).ids[-place_prompt:]
    modele.eval()
    with torch.no_grad():
        for _ in range(maximum):
            x = torch.tensor([ids[-contexte:]], dtype=torch.long, device=appareil)
            logits, _ = modele(x)
            prochain = int(logits[0, -1].argmax().item())
            if prochain == eos:
                break
            ids.append(prochain)
    modele.train()
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser(
        description="Compare le fine-tuning dialogue classique et JEPA sur PoumGPT."
    )
    parser.add_argument("--objectif", choices=("classique", "jepa"), required=True)
    parser.add_argument("--corpus", type=Path, default=RACINE / "data" / "dialogues_2m.txt")
    parser.add_argument("--tokenizer", type=Path, default=RACINE / "data" / "tokenizer_mix.json")
    parser.add_argument("--base", type=Path, default=RACINE / "checkpoints" / "gpt_30m_wikipedia.pth")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--etapes", type=int, default=500)
    parser.add_argument("--frequence-sauvegarde", type=int, default=500)
    parser.add_argument("--taille-lot", type=int, default=4)
    parser.add_argument("--taux-apprentissage", type=float, default=1e-5)
    parser.add_argument("--lambda-jepa", type=float, default=0.1)
    parser.add_argument("--ema", type=float, default=0.995)
    parser.add_argument("--graine", type=int, default=42)
    parser.add_argument("--reprendre", action="store_true")
    args = parser.parse_args()

    if args.etapes <= 0 or args.frequence_sauvegarde <= 0:
        raise ValueError("--etapes et --frequence-sauvegarde doivent être positifs.")

    for fichier in (args.corpus, args.tokenizer, args.base):
        if not fichier.is_file():
            raise FileNotFoundError(f"Fichier introuvable : {fichier}")
    if args.checkpoint.exists() and not args.reprendre:
        raise FileExistsError(
            f"{args.checkpoint} existe déjà. Choisis un autre nom ou utilise --reprendre."
        )

    random.seed(args.graine)
    torch.manual_seed(args.graine)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.graine)
    appareil = choisir_appareil()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    if bos is None or eos is None:
        raise ValueError("Le tokenizer doit contenir [BOS] et [EOS].")

    sauvegarde_base = torch.load(args.base, map_location="cpu", weights_only=False)
    configuration = sauvegarde_base["configuration"]
    if configuration["vocabulaire"] != tokenizer.get_vocab_size():
        raise ValueError("Le vocabulaire du checkpoint et le tokenizer ne correspondent pas.")
    modele = GPTBPE(**configuration).to(appareil)
    modele.load_state_dict(sauvegarde_base["model_state_dict"])
    predicteur = PredicteurLatent(configuration["largeur"]).to(appareil)
    professeur = None
    if args.objectif == "jepa":
        professeur = copy.deepcopy(modele).to(appareil).eval()
        professeur.requires_grad_(False)

    paires = lire_paires(args.corpus)
    exemples = encoder_paires(paires, tokenizer, configuration["contexte"], bos, eos)
    # Partition stable 80/10/10, identique pour toutes les graines et méthodes.
    partitions, groupes = repartir_conversations(exemples)
    entrainement = partitions["entrainement"]
    validation = partitions["validation"]
    test = partitions["test"]
    random.Random(args.graine).shuffle(entrainement)
    if len(validation) < args.taille_lot:
        raise ValueError("Pas assez d'exemples pour le lot de validation demandé.")
    if len(test) < args.taille_lot:
        raise ValueError("Pas assez d'exemples pour le lot de test demandé.")

    empreinte_corpus = empreinte_sha256(args.corpus)
    manifeste = args.corpus.with_suffix(args.corpus.suffix + ".split.json")
    manifeste.write_text(json.dumps({
        "methode": METHODE_SPLIT,
        "corpus_sha256": empreinte_corpus,
        "tailles_conversations": {nom: len(ids) for nom, ids in groupes.items()},
        "tailles_paires": {nom: len(ids) for nom, ids in partitions.items()},
        "conversation_ids": {nom: sorted(ids) for nom, ids in groupes.items()},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    optimise = list(modele.parameters()) + list(predicteur.parameters())
    optimiseur = torch.optim.AdamW(optimise, lr=args.taux_apprentissage, weight_decay=0.01)
    depart = 0
    if args.reprendre:
        sauvegarde = torch.load(args.checkpoint, map_location=appareil, weights_only=False)
        if sauvegarde["objectif"] != args.objectif:
            raise ValueError("L'objectif du checkpoint n'est pas le même.")
        if sauvegarde.get("corpus_sha256") != empreinte_corpus:
            raise ValueError("Le checkpoint ne correspond pas exactement à ce corpus.")
        if sauvegarde.get("graine") != args.graine:
            raise ValueError("Pour reprendre, garde la même graine qu'au checkpoint.")
        if sauvegarde.get("methode_split") != METHODE_SPLIT:
            raise ValueError("Le checkpoint utilise une autre méthode de découpage.")
        modele.load_state_dict(sauvegarde["model_state_dict"])
        predicteur.load_state_dict(sauvegarde["predictor_state_dict"])
        optimiseur.load_state_dict(sauvegarde["optimizer_state_dict"])
        if professeur is not None:
            professeur.load_state_dict(sauvegarde["teacher_state_dict"])
        depart = sauvegarde["etape"]

    print(f"Appareil : {appareil}")
    nombre_conversations = sum(len(ids) for ids in groupes.values())
    print(f"Paires : {len(exemples):,} ; conversations : {nombre_conversations:,} ; "
          f"entraînement : {len(entrainement):,} ; validation : {len(validation):,} ; "
          f"test : {len(test):,}")
    print(f"SHA-256 corpus : {empreinte_corpus}")
    print(f"Découpage fixe enregistré dans : {manifeste}")
    print(f"Paramètres du GPT : {nombre_parametres(modele):,}")
    print(f"Objectif : {args.objectif} ; lambda JEPA : {args.lambda_jepa if args.objectif == 'jepa' else 0}")
    print("Base inchangée :", args.base)

    val_lm, val_jepa = calculer_pertes(
        modele, professeur, predicteur, exemples, validation[:128], eos,
        args.taille_lot, appareil, args.objectif, args.lambda_jepa,
    )
    print(f"Avant — validation réponse : {val_lm:.4f}; perte JEPA : {val_jepa:.4f}")
    test_lm_initial, _ = calculer_pertes(
        modele, professeur, predicteur, exemples, test[:128], eos,
        args.taille_lot, appareil, args.objectif, args.lambda_jepa,
    )
    print(f"Avant — test réponse : {test_lm_initial:.4f}")
    debut_temps = time.time()
    for etape in range(depart, depart + args.etapes):
        depart_lot = (etape * args.taille_lot) % len(entrainement)
        indices = [entrainement[(depart_lot + j) % len(entrainement)] for j in range(args.taille_lot)]
        x, y, q, qlen, a, alen = creer_lot(exemples, indices, eos, appareil)
        modele.train()
        predicteur.train()
        logits, _ = modele(x)
        perte_lm = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
        )
        perte_jepa = torch.zeros((), device=appareil)
        if professeur is not None:
            q_repr = representation(modele, q, qlen)
            with torch.no_grad():
                a_repr = representation(professeur, a, alen)
            prediction = predicteur(q_repr)
            perte_jepa = (1 - F.cosine_similarity(prediction.float(), a_repr.float(), dim=-1)).mean()
        perte_totale = perte_lm + args.lambda_jepa * perte_jepa
        optimiseur.zero_grad(set_to_none=True)
        perte_totale.backward()
        torch.nn.utils.clip_grad_norm_(optimise, 1.0)
        optimiseur.step()
        if professeur is not None:
            with torch.no_grad():
                for cible, courant in zip(professeur.parameters(), modele.parameters()):
                    cible.mul_(args.ema).add_(courant, alpha=1 - args.ema)

        if (etape + 1) % 50 == 0 or etape == depart + args.etapes - 1:
            val_lm, val_jepa = calculer_pertes(
                modele, professeur, predicteur, exemples, validation[:128], eos,
                args.taille_lot, appareil, args.objectif, args.lambda_jepa,
            )
            print(
                f"Étape {etape + 1:,} — train token : {perte_lm.item():.4f}; "
                f"train JEPA : {perte_jepa.item():.4f}; "
                f"validation réponse : {val_lm:.4f}; validation JEPA : {val_jepa:.4f}; "
                f"durée : {time.time() - debut_temps:.0f} s"
            )

        if (etape + 1) % args.frequence_sauvegarde == 0 or etape == depart + args.etapes - 1:
            sauvegarder(args.checkpoint, modele, optimiseur, professeur, predicteur,
                        configuration, args.objectif, etape + 1, {
                            "graine": args.graine,
                            "corpus_sha256": empreinte_corpus,
                            "methode_split": METHODE_SPLIT,
                        })

    perte_test, _ = calculer_pertes(
        modele, professeur, predicteur, exemples, test[:128], eos,
        args.taille_lot, appareil, args.objectif, args.lambda_jepa,
    )
    print(f"Test final — perte réponse : {perte_test:.4f}")

    exemple = exemples[test[0]][4]
    print("\nQuestion de test :", exemple)
    print("Réponse générée :", generer(
        modele, tokenizer, exemple, appareil,
        configuration["contexte"], eos,
    ))
    print("Checkpoint sauvegardé dans", args.checkpoint)


if __name__ == "__main__":
    main()
