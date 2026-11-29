import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset


RACINE_PROJET = Path(__file__).resolve().parent.parent


def formater_conversation(enregistrement: dict) -> str:
    lignes = []
    contexte = (enregistrement.get("context") or "").strip()
    if contexte:
        lignes.append(f"system: {contexte}")

    for message in enregistrement.get("conversation") or []:
        role = message.get("role")
        contenu = (message.get("text") or "").strip()
        if role in {"user", "assistant"} and contenu:
            lignes.append(f"{role}: {contenu}")

    if not any(ligne.startswith("user:") for ligne in lignes):
        return ""
    if not any(ligne.startswith("assistant:") for ligne in lignes):
        return ""
    return "\n".join(lignes) + "\n\n"


def extraire(max_caracteres: int, sortie: Path, metadonnees: Path) -> None:
    if max_caracteres <= 0:
        raise ValueError("--max-caracteres doit être supérieur à zéro.")

    print(f"Lecture en flux des dialogues français, objectif : {max_caracteres:,} caractères...")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    temporaire = sortie.with_name(sortie.name + ".tmp")
    metadonnees.parent.mkdir(parents=True, exist_ok=True)
    temporaire_meta = metadonnees.with_name(metadonnees.name + ".tmp")
    dialogues = load_dataset(
        "angeluriot/french_instruct",
        split="train",
        streaming=True,
    )

    total = 0
    nombre = 0
    compteurs = {cle: Counter() for cle in ("source", "author", "style")}
    with temporaire.open("w", encoding="utf-8") as fichier, temporaire_meta.open("w", encoding="utf-8") as fichier_meta:
        for enregistrement in dialogues:
            texte = formater_conversation(enregistrement)
            if not texte:
                continue

            # Ne jamais couper une conversation au milieu d'un message.
            if total + len(texte) > max_caracteres:
                break
            fichier.write(texte)
            metadonnees_exemple = {
                "index": nombre,
                "conversation_sha256": hashlib.sha256(texte.strip().encode("utf-8")).hexdigest(),
                "caracteres": len(texte),
                "source": enregistrement.get("source"),
                "author": enregistrement.get("author"),
                "style": enregistrement.get("style"),
            }
            fichier_meta.write(json.dumps(metadonnees_exemple, ensure_ascii=False) + "\n")
            for cle in compteurs:
                compteurs[cle][str(metadonnees_exemple[cle] or "inconnu")] += len(texte)
            total += len(texte)
            nombre += 1

            if nombre % 100 == 0:
                print(f"Exemples : {nombre:,} — caractères : {total:,}")
    temporaire.replace(sortie)
    temporaire_meta.replace(metadonnees)

    print(f"Corpus de dialogues créé : {total:,} caractères dans {sortie}")
    print(f"Métadonnées par conversation : {metadonnees}")
    for cle, compteur in compteurs.items():
        print(f"Caractères par {cle} :")
        for valeur, caracteres in compteur.most_common():
            print(f"  {valeur}: {caracteres:,}")


def main() -> None:
    analyseur = argparse.ArgumentParser(
        description="Extrait des conversations françaises au format user/assistant."
    )
    analyseur.add_argument(
        "--max-caracteres",
        type=int,
        default=2_000_000,
        help="plafond de caractères (défaut : 2 millions)",
    )
    analyseur.add_argument(
        "--sortie",
        type=Path,
        default=None,
        help="fichier de sortie (par défaut : data/dialogues_<taille>.txt)",
    )
    analyseur.add_argument(
        "--metadonnees",
        type=Path,
        default=None,
        help="fichier JSONL de provenance (par défaut : <sortie>.metadata.jsonl)",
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
        sortie = RACINE_PROJET / "data" / f"dialogues_{nom_taille}.txt"
    metadonnees = arguments.metadonnees or sortie.with_suffix(sortie.suffix + ".metadata.jsonl")
    extraire(arguments.max_caracteres, sortie, metadonnees)


if __name__ == "__main__":
    main()
