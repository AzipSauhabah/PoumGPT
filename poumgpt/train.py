import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .tokenizer import CharacterTokenizer
from .modele import MiniTransformer
from .appareil import choisir_appareil


# Réglages
TAILLE_CONTEXTE = 256
TAILLE_LOT = 16
TAILLE_EMBEDDING = 64
TETES = 4
ETAPES = 3000
RACINE_PROJET = Path(__file__).resolve().parent.parent
FICHIER_CORPUS = RACINE_PROJET / "data" / "corpus.txt"
FICHIER_MODELE = RACINE_PROJET / "checkpoints" / "mini_transformer.pth"

analyseur = argparse.ArgumentParser(description="Entraîne PoumGPT sur un corpus local.")
analyseur.add_argument(
    "--corpus",
    type=Path,
    default=FICHIER_CORPUS,
    help="fichier texte à utiliser (par défaut : data/corpus.txt)",
)
analyseur.add_argument(
    "--etapes",
    type=int,
    default=ETAPES,
    help=f"nombre d'étapes d'entraînement (défaut : {ETAPES})",
)
analyseur.add_argument(
    "--taux-apprentissage",
    type=float,
    default=0.001,
    help="taux d'apprentissage (défaut : 0.001)",
)
analyseur.add_argument(
    "--reinitialiser-optimiseur",
    action="store_true",
    help="garder les poids du modèle mais repartir avec un optimiseur neuf",
)
arguments = analyseur.parse_args()
FICHIER_CORPUS = arguments.corpus
ETAPES = arguments.etapes

appareil = choisir_appareil()
print("Appareil :", appareil)
print("Corpus :", FICHIER_CORPUS)

with open(FICHIER_CORPUS, "r", encoding="utf-8") as fichier:
    texte = fichier.read().lower()

# Charge l'alphabet sauvegardé avec le modèle, s'il existe.
ancienne_sauvegarde = None
if os.path.exists(FICHIER_MODELE):
    ancienne_sauvegarde = torch.load(
        FICHIER_MODELE,
        map_location=appareil,
    )

if isinstance(ancienne_sauvegarde, dict) and "alphabet" in ancienne_sauvegarde:
    tokenizer = CharacterTokenizer(ancienne_sauvegarde["alphabet"])
else:
    # Pour l'ancienne sauvegarde, qui ne contenait pas encore l'alphabet.
    tokenizer = CharacterTokenizer.depuis_texte(texte)

liste_identifiants = tokenizer.encoder(texte)
identifiants = torch.tensor(liste_identifiants, dtype=torch.long)
caracteres_inconnus = len(texte) - len(liste_identifiants)
if caracteres_inconnus:
    print(
        f"Caractères ignorés, absents du vocabulaire : {caracteres_inconnus:,} "
        f"({caracteres_inconnus / len(texte):.2%})"
    )

if len(identifiants) <= TAILLE_CONTEXTE + 1:
    raise ValueError("Le corpus est trop court pour entraîner le modèle.")

modele = MiniTransformer(
    vocabulaire=len(tokenizer.alphabet),
    taille_contexte=TAILLE_CONTEXTE,
    taille_embedding=TAILLE_EMBEDDING,
    tetes=TETES,
).to(appareil)

print(
    "Paramètres entraînables :",
    sum(p.numel() for p in modele.parameters()),
)

optimiseur = torch.optim.AdamW(
    modele.parameters(),
    lr=arguments.taux_apprentissage,
)

# Recharge les poids déjà appris.
if ancienne_sauvegarde is not None:
    if "model_state_dict" in ancienne_sauvegarde:
        poids = dict(ancienne_sauvegarde["model_state_dict"])
        positions_anciennes = poids["positions.weight"]
        contexte_modifie = positions_anciennes.shape != modele.positions.weight.shape

        if contexte_modifie:
            positions_nouvelles = modele.positions.weight.detach().clone()
            positions_a_garder = min(
                positions_anciennes.shape[0], positions_nouvelles.shape[0]
            )
            positions_nouvelles[:positions_a_garder] = positions_anciennes[
                :positions_a_garder
            ]
            poids["positions.weight"] = positions_nouvelles
            print(
                "Fenêtre élargie :",
                f"{positions_anciennes.shape[0]} → {positions_nouvelles.shape[0]} caractères.",
            )

        modele.load_state_dict(poids)

        reinitialiser_optimiseur = (
            contexte_modifie or arguments.reinitialiser_optimiseur
        )
        if (
            "optimizer_state_dict" in ancienne_sauvegarde
            and not reinitialiser_optimiseur
        ):
            optimiseur.load_state_dict(
                ancienne_sauvegarde["optimizer_state_dict"]
            )
        elif reinitialiser_optimiseur:
            print(
                "Optimiseur réinitialisé ; les poids appris du modèle sont conservés."
            )

        for groupe in optimiseur.param_groups:
            groupe["lr"] = arguments.taux_apprentissage

        print("Modèle rechargé : l'entraînement continue.")
    else:
        # Format de l'ancienne sauvegarde : les poids seuls.
        modele.load_state_dict(ancienne_sauvegarde)
        print("Ancienne sauvegarde rechargée.")
else:
    print("Aucune sauvegarde : entraînement depuis zéro.")


def creer_lot():
    debuts = torch.randint(
        0,
        len(identifiants) - TAILLE_CONTEXTE - 1,
        (TAILLE_LOT,),
    )

    x = torch.stack(
        [identifiants[i : i + TAILLE_CONTEXTE] for i in debuts]
    )
    y = torch.stack(
        [identifiants[i + 1 : i + TAILLE_CONTEXTE + 1] for i in debuts]
    )

    return x.to(appareil), y.to(appareil)


# Continue l'entraînement à partir des paramètres rechargés.
for etape in range(ETAPES):
    x, y = creer_lot()
    logits = modele(x)

    perte = F.cross_entropy(
        logits.reshape(-1, len(tokenizer.alphabet)),
        y.reshape(-1),
    )

    optimiseur.zero_grad()
    perte.backward()
    optimiseur.step()

    if etape % 150 == 0:
        print(f"Étape {etape:4d} — erreur : {perte.item():.3f}")


# Sauvegarde les poids, l'alphabet et l'état de l'optimiseur.
sauvegarde = {
    "model_state_dict": modele.state_dict(),
    "optimizer_state_dict": optimiseur.state_dict(),
    "alphabet": tokenizer.alphabet,
    "taille_contexte": TAILLE_CONTEXTE,
    "taille_embedding": TAILLE_EMBEDDING,
    "tetes": TETES,
}

fichier_temporaire = FICHIER_MODELE.with_suffix(".pth.tmp")
torch.save(sauvegarde, fichier_temporaire)
os.replace(fichier_temporaire, FICHIER_MODELE)
print("Modèle et vocabulaire sauvegardés dans", FICHIER_MODELE)
