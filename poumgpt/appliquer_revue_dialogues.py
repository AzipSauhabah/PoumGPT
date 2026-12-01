"""Construit un corpus SFT à partir d'un lot CSV relu par une personne."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def appliquer(relecture: Path, sortie: Path, forcer: bool = False, reviseur: str = "assistant_ia") -> None:
    with relecture.open(encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        requis = {"id", "source", "author", "style", "question", "answer", "decision_keep_or_reject"}
        manquants = requis.difference(lecteur.fieldnames or [])
        if manquants:
            raise ValueError(f"Colonnes CSV manquantes : {', '.join(sorted(manquants))}")
        lignes = list(lecteur)
    if not lignes:
        raise ValueError("Le fichier de revue est vide.")

    decisions = []
    for numero, ligne in enumerate(lignes, start=2):
        choix = (ligne.get("decision_keep_or_reject") or "").strip().lower()
        if choix not in {"keep", "reject"}:
            raise ValueError(f"Ligne {numero}: indique keep ou reject avant de continuer.")
        if choix == "keep":
            question = (ligne.get("question") or "").strip()
            reponse = (ligne.get("answer") or "").strip()
            if not question or not reponse:
                raise ValueError(f"Ligne {numero}: question ou réponse vide.")
            decisions.append((ligne, question, reponse))

    if len(decisions) < 20:
        raise ValueError(
            f"Seulement {len(decisions)} exemples gardés; le fine-tuner en demande au moins 20."
        )

    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie_meta = sortie.with_suffix(sortie.suffix + ".metadata.jsonl")
    existants = [chemin for chemin in (sortie, sortie_meta) if chemin.exists()]
    if existants and not forcer:
        noms = ", ".join(str(chemin) for chemin in existants)
        raise FileExistsError(
            f"Sortie déjà présente ({noms}). Supprime-la ou relance avec --forcer pour la remplacer."
        )
    temporaire = sortie.with_name(sortie.name + ".tmp")
    temporaire_meta = sortie_meta.with_name(sortie_meta.name + ".tmp")
    with temporaire.open("w", encoding="utf-8", newline="") as texte, temporaire_meta.open(
        "w", encoding="utf-8"
    ) as meta_fichier:
        for index, (ligne, question, reponse) in enumerate(decisions):
            bloc = f"user: {question}\nassistant: {reponse}\n\n"
            empreinte = hashlib.sha256(bloc.strip().encode("utf-8")).hexdigest()
            texte.write(bloc)
            meta_fichier.write(json.dumps({
                "index": index,
                "conversation_sha256": empreinte,
                "caracteres": len(bloc),
                "source": ligne.get("source", ""),
                "author": ligne.get("author", ""),
                "style": ligne.get("style", ""),
                "origine_id": ligne.get("id", ""),
                "revue_humaine": reviseur == "humain",
                "revue_par": reviseur,
            }, ensure_ascii=False) + "\n")
    temporaire.replace(sortie)
    temporaire_meta.replace(sortie_meta)
    print(f"Exemples relus retenus : {len(decisions)}")
    print(f"Corpus créé : {sortie}")
    print(f"Métadonnées : {sortie_meta}")


def main() -> None:
    racine = Path(__file__).resolve().parent.parent
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--relecture", type=Path, default=racine / "data" / "curation_review_batch_01.csv")
    analyseur.add_argument("--sortie", type=Path, default=racine / "data" / "dialogues_curated.txt")
    analyseur.add_argument("--forcer", action="store_true", help="remplacer une sortie déjà présente")
    analyseur.add_argument("--reviseur", choices=("assistant_ia", "humain"), default="assistant_ia")
    args = analyseur.parse_args()
    appliquer(args.relecture, args.sortie, args.forcer, args.reviseur)


if __name__ == "__main__":
    main()
