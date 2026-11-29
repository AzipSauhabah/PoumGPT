from pathlib import Path

from datasets import load_dataset


RACINE_PROJET = Path(__file__).resolve().parent.parent
FICHIER_CORPUS = RACINE_PROJET / "data" / "corpus.txt"

print("Lecture du premier livre...")

livres = load_dataset(
    "PleIAs/French-PD-Books",
    split="train",
    streaming=True,
)

livre = next(iter(livres))
texte = livre["complete_text"]

# Petit extrait pour notre expérience, pas le livre entier.
texte = texte[:1_000_000]

with open(FICHIER_CORPUS, "w", encoding="utf-8") as fichier:
    fichier.write(texte)

print(f"Corpus créé : {len(texte):,} caractères dans {FICHIER_CORPUS}")
