"""Extrait à la demande de petits échantillons de plusieurs corpus HF."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset


RACINE_PROJET = Path(__file__).resolve().parent.parent
LICENCES_SCIENCE_AUTORISEES = (
    "cc0",
    "cc-by",
    "cc-by-sa",
    "licence-ouverte",
    "etalab",
)
LICENCES_SOURCES = {
    "fineweb2": "ODC-By 1.0 (jeu dérivé de CommonCrawl)",
    "livres": "textes du domaine public selon la fiche du jeu",
    "science": "licences libres filtrées par ligne ; termes additionnels exclus",
    "wikipedia": "CC-BY-SA 3.0 et GFDL ; attribution et partage à l'identique à respecter",
}


def documents(source: str):
    if source == "fineweb2":
        lignes = load_dataset(
            "HuggingFaceFW/fineweb-2",
            name="fra_Latn",
            split="train",
            streaming=True,
        )
        for ligne in lignes:
            yield ligne.get("text", "")
    elif source == "livres":
        lignes = load_dataset(
            "PleIAs/French-PD-Books",
            split="train",
            streaming=True,
        )
        for ligne in lignes:
            yield ligne.get("complete_text", "")
    elif source == "science":
        lignes = load_dataset(
            "PleIAs/French-Science-Commons",
            split="train",
            streaming=True,
        )
        for ligne in lignes:
            licence = str(ligne.get("license", "")).lower()
            langue = str(ligne.get("language", "")).lower()
            conditions = ligne.get("terms")
            conditions = str(conditions).strip() if conditions else ""
            if langue.startswith("fr") and any(
                licence.startswith(prefix) for prefix in LICENCES_SCIENCE_AUTORISEES
            ) and not conditions:
                yield ligne.get("text", "")
    elif source == "wikipedia":
        lignes = load_dataset(
            "wikimedia/wikipedia",
            name="20231101.fr",
            split="train",
            streaming=True,
        )
        for ligne in lignes:
            titre = str(ligne.get("title", "")).strip()
            texte = str(ligne.get("text", "")).strip()
            yield f"{titre}\n{texte}" if titre else texte
    else:
        raise ValueError(f"Source inconnue : {source}")


def extraire(
    sources: list[str], quota: int, sortie: Path, debut_caracteres: int = 0
) -> None:
    if quota <= 0:
        raise ValueError("--quota-par-source doit être supérieur à zéro.")
    if debut_caracteres < 0:
        raise ValueError("--debut-caracteres-par-source ne peut pas être négatif.")
    if len(set(sources)) != len(sources):
        raise ValueError("Chaque source ne peut apparaître qu'une fois.")

    sortie.parent.mkdir(parents=True, exist_ok=True)
    flux = {source: iter(documents(source)) for source in sources}
    totaux = {source: 0 for source in sources}
    sautes = {source: 0 for source in sources}
    dernier_affichage = {source: 0 for source in sources}
    epuises = set()

    print("Sources :", ", ".join(sources))
    if debut_caracteres:
        print(f"Départ après {debut_caracteres:,} caractères ignorés par source")
    print(f"Quota : {quota:,} caractères par source")
    print("Les jeux sont lus en streaming ; le corpus complet n'est pas téléchargé.")

    with sortie.open("w", encoding="utf-8") as fichier:
        while len(epuises) < len(sources):
            progression = False
            for source in sources:
                if source in epuises or totaux[source] >= quota:
                    epuises.add(source)
                    continue
                try:
                    texte = next(flux[source])
                except StopIteration:
                    epuises.add(source)
                    print(f"{source} : fin du flux après {totaux[source]:,} caractères")
                    continue

                texte = str(texte).strip()
                if len(texte) < 100:
                    continue
                if sautes[source] < debut_caracteres:
                    a_sauter = min(len(texte), debut_caracteres - sautes[source])
                    sautes[source] += a_sauter
                    texte = texte[a_sauter:]
                    if not texte:
                        continue
                restant = quota - totaux[source]
                extrait = texte[:restant]
                fichier.write("\n\n" + extrait + "\n\n")
                totaux[source] += len(extrait)
                progression = True
                if (
                    totaux[source] - dernier_affichage[source] >= 500_000
                    or totaux[source] >= quota
                ):
                    print(f"{source} : {totaux[source]:,}/{quota:,} caractères", end="\r")
                    dernier_affichage[source] = totaux[source]
                if totaux[source] >= quota:
                    epuises.add(source)
            if not progression and len(epuises) < len(sources):
                # Des lignes vides ou filtrées ne comptent pas comme progression;
                # les flux continuent jusqu'à trouver un document exploitable.
                continue

    manifeste = {
        "corpus": str(sortie.name),
        "sources_huggingface": sources,
        "licences_indiquees": {source: LICENCES_SOURCES[source] for source in sources},
        "caracteres_par_source": totaux,
        "caracteres_ignores_au_debut_par_source": sautes,
        "filtre_licences_science": list(LICENCES_SCIENCE_AUTORISEES),
        "methode": "streaming entrelacé, quota de caractères égal par source",
    }
    chemin_manifeste = sortie.with_suffix(sortie.suffix + ".sources.json")
    chemin_manifeste.write_text(
        json.dumps(manifeste, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nCorpus créé : {sortie}")
    print(f"Provenance enregistrée dans : {chemin_manifeste}")


def main() -> None:
    analyseur = argparse.ArgumentParser(
        description="Construit un corpus français borné en mêlant plusieurs sources Hugging Face."
    )
    analyseur.add_argument(
        "--sources",
        nargs="+",
        choices=("fineweb2", "livres", "science", "wikipedia"),
        default=("fineweb2", "livres", "science"),
    )
    analyseur.add_argument("--quota-par-source", type=int, default=5_000_000)
    analyseur.add_argument("--debut-caracteres-par-source", type=int, default=0)
    analyseur.add_argument("--sortie", type=Path, default=None)
    arguments = analyseur.parse_args()
    sortie = arguments.sortie
    if sortie is None:
        caracteres_cibles = arguments.quota_par_source * len(arguments.sources)
        nom_taille = (
            f"{caracteres_cibles / 1_000_000:g}m"
            if caracteres_cibles % 1_000_000 == 0
            else str(caracteres_cibles)
        )
        sortie = RACINE_PROJET / "data" / f"corpus_mix_{nom_taille}.txt"
    extraire(
        arguments.sources,
        arguments.quota_par_source,
        sortie,
        arguments.debut_caracteres_par_source,
    )


if __name__ == "__main__":
    main()
