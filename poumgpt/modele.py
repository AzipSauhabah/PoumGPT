import torch
import torch.nn as nn


class BlocTransformer(nn.Module):
    def __init__(self, taille_embedding, tetes):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            taille_embedding,
            tetes,
            batch_first=True,
        )
        self.norme1 = nn.LayerNorm(taille_embedding)
        self.norme2 = nn.LayerNorm(taille_embedding)
        self.reseau = nn.Sequential(
            nn.Linear(taille_embedding, 4 * taille_embedding),
            nn.GELU(),
            nn.Linear(4 * taille_embedding, taille_embedding),
        )

    def forward(self, x):
        longueur = x.size(1)
        appareil = x.device

        # Le masque empêche le modèle de regarder les caractères futurs.
        masque = torch.triu(
            torch.ones(longueur, longueur, device=appareil, dtype=torch.bool),
            diagonal=1,
        )

        attention, _ = self.attention(
            x, x, x, attn_mask=masque, need_weights=False
        )
        x = self.norme1(x + attention)
        x = self.norme2(x + self.reseau(x))
        return x


class MiniTransformer(nn.Module):
    def __init__(
        self,
        vocabulaire,
        taille_contexte=64,
        taille_embedding=64,
        tetes=4,
    ):
        super().__init__()
        self.taille_contexte = taille_contexte
        self.tokens = nn.Embedding(vocabulaire, taille_embedding)
        self.positions = nn.Embedding(taille_contexte, taille_embedding)
        self.bloc = BlocTransformer(taille_embedding, tetes)
        self.sortie = nn.Linear(taille_embedding, vocabulaire)

    def forward(self, x):
        longueur = x.size(1)
        positions = torch.arange(longueur, device=x.device)

        representation = self.tokens(x) + self.positions(positions)
        representation = self.bloc(representation)
        return self.sortie(representation)
