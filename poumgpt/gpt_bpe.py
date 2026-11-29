import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionCausale(nn.Module):
    def __init__(self, largeur: int, tetes: int, contexte: int, dropout: float):
        super().__init__()
        if largeur % tetes != 0:
            raise ValueError("La largeur doit être divisible par le nombre de têtes.")

        self.tetes = tetes
        self.dimension_tete = largeur // tetes
        self.qkv = nn.Linear(largeur, 3 * largeur)
        self.projection = nn.Linear(largeur, largeur)
        self.dropout = nn.Dropout(dropout)
        masque = torch.triu(torch.ones(contexte, contexte, dtype=torch.bool), diagonal=1)
        self.register_buffer("masque_futur", masque, persistent=False)

    def forward(self, x):
        lot, longueur, largeur = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def separer_tetes(tenseur):
            return tenseur.view(
                lot, longueur, self.tetes, self.dimension_tete
            ).transpose(1, 2)

        q, k, v = map(separer_tetes, (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dimension_tete)
        scores = scores.masked_fill(self.masque_futur[:longueur, :longueur], float("-inf"))
        poids = self.dropout(F.softmax(scores, dim=-1))
        sortie = poids @ v
        sortie = sortie.transpose(1, 2).contiguous().view(lot, longueur, largeur)
        return self.dropout(self.projection(sortie))


class BlocGPT(nn.Module):
    def __init__(self, largeur: int, tetes: int, contexte: int, dropout: float):
        super().__init__()
        self.norme1 = nn.LayerNorm(largeur)
        self.attention = AttentionCausale(largeur, tetes, contexte, dropout)
        self.norme2 = nn.LayerNorm(largeur)
        self.reseau = nn.Sequential(
            nn.Linear(largeur, 4 * largeur),
            nn.GELU(),
            nn.Linear(4 * largeur, largeur),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.norme1(x))
        return x + self.reseau(self.norme2(x))


class GPTBPE(nn.Module):
    """Petit GPT décodeur dont les poids commencent avec une initialisation aléatoire."""

    def __init__(
        self,
        vocabulaire: int,
        contexte: int = 256,
        largeur: int = 256,
        tetes: int = 4,
        blocs: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.contexte = contexte
        self.vocabulaire = vocabulaire
        self.largeur = largeur
        self.tetes = tetes
        self.nombre_blocs = blocs

        self.tokens = nn.Embedding(vocabulaire, largeur)
        self.positions = nn.Embedding(contexte, largeur)
        self.blocs = nn.Sequential(
            *[
                BlocGPT(largeur, tetes, contexte, dropout)
                for _ in range(blocs)
            ]
        )
        self.norme_finale = nn.LayerNorm(largeur)
        self.dropout = nn.Dropout(dropout)
        self.apply(self._initialiser)

    @staticmethod
    def _initialiser(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, identifiants, cibles=None):
        lot, longueur = identifiants.shape
        if longueur > self.contexte:
            raise ValueError(
                f"Séquence de {longueur} tokens, contexte maximal {self.contexte}."
            )

        positions = torch.arange(longueur, device=identifiants.device)
        x = self.dropout(self.tokens(identifiants) + self.positions(positions))
        x = self.norme_finale(self.blocs(x))

        # L'embedding des tokens sert aussi de matrice de sortie (poids liés).
        logits = F.linear(x, self.tokens.weight)
        perte = None
        if cibles is not None:
            perte = F.cross_entropy(
                logits.reshape(-1, self.vocabulaire),
                cibles.reshape(-1),
            )
        return logits, perte


def nombre_parametres(modele: nn.Module) -> int:
    return sum(parametre.numel() for parametre in modele.parameters())
