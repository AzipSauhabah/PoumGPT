"""Construit un sous-corpus de dialogues à partir des métadonnées de provenance."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def filtrer(corpus: Path, metadonnees: Path, sortie: Path, auteur: str, style: str) -> None:
    texte = corpus.read_bytes().decode("utf-8")
    lignes_meta = [
        json.loads(ligne)
        for ligne in metadonnees.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie_meta = sortie.with_suffix(sortie.suffix + ".metadata.jsonl")
    temp, temp_meta = sortie.with_name(sortie.name + ".tmp"), sortie_meta.with_name(sortie_meta.name + ".tmp")
    position = 0
    retenus = caracteres = 0
    sources = Counter()

    with temp.open("w", encoding="utf-8", newline="") as fichier, temp_meta.open(
        "w", encoding="utf-8"
    ) as fichier_meta:
        for numero, meta in enumerate(lignes_meta):
            longueur = meta.get("caracteres")
            if not isinstance(longueur, int) or longueur < 0:
                raise ValueError(f"Longueur invalide dans les métadonnées, entrée {numero}.")
            bloc = texte[position:position + longueur]
            if len(bloc) != longueur:
                raise ValueError(f"Corpus tronqué à l'entrée {numero}.")
            position += longueur
            empreinte = hashlib.sha256(bloc.strip().encode("utf-8")).hexdigest()
            if empreinte != meta.get("conversation_sha256"):
                raise ValueError(f"Empreinte invalide à l'entrée {numero}.")

            auteur_ok = auteur == "all" or meta.get("author") == auteur
            style_ok = style == "all" or meta.get("style") == style
            if not (auteur_ok and style_ok):
                continue

            fichier.write(bloc)
            ligne = {**meta, "index": retenus}
            fichier_meta.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            retenus += 1
            caracteres += longueur
            sources[str(meta.get("source") or "inconnu")] += longueur

    if position != len(texte):
        temp.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
        raise ValueError(f"{len(texte) - position} caractères du corpus n'ont pas de métadonnées.")
    if not retenus:
        temp.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
        raise ValueError("Aucune conversation ne correspond aux filtres.")

    temp.replace(sortie)
    temp_meta.replace(sortie_meta)
    print(f"Conversations retenues : {retenus:,}")
    print(f"Caractères retenus : {caracteres:,}")
    print(f"Corpus : {sortie}")
    print(f"Métadonnées : {sortie_meta}")
    for source, nombre in sources.most_common():
        print(f"  {source}: {nombre:,} caractères")


def main() -> None:
    racine = Path(__file__).resolve().parent.parent
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--corpus", type=Path, default=racine / "data" / "dialogues_10m_auditable.txt")
    analyseur.add_argument("--metadonnees", type=Path, default=None)
    analyseur.add_argument("--sortie", type=Path, default=racine / "data" / "dialogues_human_authored.txt")
    analyseur.add_argument("--auteur", choices=("human", "chatbot", "all"), default="human")
    analyseur.add_argument("--style", choices=("human", "chatbot", "all"), default="all")
    args = analyseur.parse_args()
    meta = args.metadonnees or args.corpus.with_suffix(args.corpus.suffix + ".metadata.jsonl")
    if not args.corpus.is_file() or not meta.is_file():
        raise FileNotFoundError("Le corpus et son fichier de métadonnées sont nécessaires.")
    filtrer(args.corpus, meta, args.sortie, args.auteur, args.style)


if __name__ == "__main__":
    main()
