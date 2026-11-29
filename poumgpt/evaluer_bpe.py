"""Compare des checkpoints BPE sur exactement le même texte tenu à l'écart."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .appareil import choisir_appareil
from .gpt_bpe import GPTBPE


def evaluer(checkpoint: Path, corpus: Path, tokenizer: Tokenizer, appareil: str) -> None:
    sauvegarde = torch.load(checkpoint, map_location=appareil, weights_only=False)
    modele = GPTBPE(**sauvegarde["configuration"]).to(appareil)
    modele.load_state_dict(sauvegarde["model_state_dict"])
    modele.eval()

    texte = corpus.read_text(encoding="utf-8")
    identifiants = tokenizer.encode(texte).ids
    contexte = modele.contexte
    donnees = torch.tensor(identifiants, dtype=torch.int32, device=appareil)
    somme_pertes = torch.zeros((), device=appareil)
    tokens_evalues = 0

    with torch.no_grad():
        for debut in range(0, len(donnees) - 1, contexte):
            fenetre = donnees[debut : debut + contexte + 1]
            if len(fenetre) < 2:
                continue
            entree = fenetre[:-1].long().unsqueeze(0)
            cible = fenetre[1:].long().unsqueeze(0)
            logits, _ = modele(entree)
            somme_pertes += F.cross_entropy(
                logits.reshape(-1, modele.vocabulaire),
                cible.reshape(-1),
                reduction="sum",
            )
            tokens_evalues += cible.numel()

    perte_moyenne = (somme_pertes / tokens_evalues).item()
    print(
        f"{checkpoint.name} — perte sur {tokens_evalues:,} tokens Wikipédia : "
        f"{perte_moyenne:.4f}"
    )
    del modele, donnees


def main() -> None:
    racine = Path(__file__).resolve().parent.parent
    analyseur = argparse.ArgumentParser(
        description="Évalue plusieurs checkpoints sur le même corpus BPE tenu à l'écart."
    )
    analyseur.add_argument("--corpus", type=Path, required=True)
    analyseur.add_argument("--tokenizer", type=Path, default=racine / "data" / "tokenizer_mix.json")
    analyseur.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    arguments = analyseur.parse_args()

    if not arguments.corpus.is_file():
        raise FileNotFoundError(f"Texte d'évaluation absent : {arguments.corpus}")
    tokenizer = Tokenizer.from_file(str(arguments.tokenizer))
    appareil = choisir_appareil()
    print("Appareil :", appareil)
    for checkpoint in arguments.checkpoints:
        evaluer(checkpoint, arguments.corpus, tokenizer, appareil)


if __name__ == "__main__":
    main()
