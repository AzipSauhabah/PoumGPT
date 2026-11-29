import argparse
from pathlib import Path

from datasets import load_dataset


RACINE_PROJET = Path(__file__).resolve().parent.parent


def extraire(max_caracteres: int, sortie: Path) -> None:
    """Écrit un extrait borné du jeu de données, sans télécharger tout le corpus."""
    if max_caracteres <= 0:
        raise ValueError("--max-caracteres doit être supérieur à zéro.")

    print(f"Lecture en flux, objectif : {max_caracteres:,} caractères...")
    sortie.parent.mkdir(parents=True, exist_ok=True)

    livres = load_dataset(
        "PleIAs/French-PD-Books",
        split="train",
        streaming=True,
    )

    total = 0
    with sortie.open("w", encoding="utf-8") as fichier:
        for livre in livres:
            texte = livre.get("complete_text") or ""
            if not texte:
                continue

            restant = max_caracteres - total
            extrait = texte[:restant]
            fichier.write(extrait)
            total += len(extrait)
            print(f"Livre : {livre.get('title', 'sans titre')} — total : {total:,}")

            if total >= max_caracteres:
                break

    print(f"Corpus créé : {total:,} caractères dans {sortie}")


def main() -> None:
    analyseur = argparse.ArgumentParser(
        description="Extrait une quantité bornée de textes français en streaming."
    )
    analyseur.add_argument(
        "--max-caracteres",
        type=int,
        default=5_000_000,
        help="plafond de caractères à écrire (défaut : 5 millions)",
    )
    analyseur.add_argument(
        "--sortie",
        type=Path,
        default=None,
        help="fichier de sortie (par défaut, data/corpus_<taille>m.txt)",
    )
    arguments = analyseur.parse_args()
    sortie = arguments.sortie
    if sortie is None:
        taille_millions = arguments.max_caracteres / 1_000_000
        nom_taille = (
            f"{taille_millions:g}m"
            if taille_millions.is_integer()
            else f"{arguments.max_caracteres}"
        )
        sortie = RACINE_PROJET / "data" / f"corpus_{nom_taille}.txt"
    extraire(arguments.max_caracteres, sortie)


if __name__ == "__main__":
    main()
