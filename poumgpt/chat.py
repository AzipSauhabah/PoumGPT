import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .tokenizer import CharacterTokenizer
from .modele import MiniTransformer
from .terminal_ui import TerminalUI
from .appareil import choisir_appareil


RACINE_PROJET = Path(__file__).resolve().parent.parent
FICHIER_MODELE = RACINE_PROJET / "checkpoints" / "mini_transformer.pth"
FICHIER_CONVERSATION = RACINE_PROJET / "conversations" / "conversation.json"
NOUVEAUX_TOKENS = 120
TEMPERATURE = 0.8
TAILLE_NGRAMME_ANTI_REPETITION = 12

appareil = choisir_appareil()
sauvegarde = torch.load(FICHIER_MODELE, map_location=appareil)

tokenizer = CharacterTokenizer(sauvegarde["alphabet"])
taille_contexte = sauvegarde["taille_contexte"]

modele = MiniTransformer(
    vocabulaire=len(tokenizer.alphabet),
    taille_contexte=taille_contexte,
    taille_embedding=sauvegarde["taille_embedding"],
    tetes=sauvegarde["tetes"],
).to(appareil)

modele.load_state_dict(sauvegarde["model_state_dict"])
modele.eval()


def nouveaux_messages():
    return [{"role": "system", "content": "Tu es un assistant."}]


if FICHIER_CONVERSATION.exists():
    with open(FICHIER_CONVERSATION, "r", encoding="utf-8") as fichier:
        messages = json.load(fichier)
else:
    messages = nouveaux_messages()


def sauvegarder_conversation():
    temporaire = FICHIER_CONVERSATION.with_suffix(".json.tmp")
    with open(temporaire, "w", encoding="utf-8") as fichier:
        json.dump(messages, fichier, ensure_ascii=False, indent=2)
    os.replace(temporaire, FICHIER_CONVERSATION)


def construire_prompt():
    lignes = [
        f"{message['role']}: {message['content']}"
        for message in messages
    ]
    lignes.append("assistant:")
    return "\n".join(lignes)


ui = TerminalUI()
ui.start(messages, appareil, taille_contexte, str(FICHIER_CONVERSATION))
ui.prete()


def repondre(prompt):
    ids_prompt = tokenizer.encoder(prompt.lower())

    if not ids_prompt:
        return "", 0, 0, len(prompt)

    ids_contexte = ids_prompt[-taille_contexte:]
    inconnus = len(prompt.lower()) - len(ids_prompt)
    coupes = max(0, len(ids_prompt) - taille_contexte)

    contexte = torch.tensor(
        [ids_contexte],
        dtype=torch.long,
        device=appareil,
    )
    ids_generes = []
    sequence_ids = list(ids_contexte)

    ui.set_status("réfléchit…")
    for etape in range(NOUVEAUX_TOKENS):
        entree = contexte[:, -taille_contexte:]

        with torch.no_grad():
            logits = modele(entree)[0, -1].float()

            # Échantillonne parmi les suites plausibles au lieu de choisir
            # toujours le même caractère le plus probable.
            logits = logits / TEMPERATURE

            # Évite de retomber dans une suite de 12 caractères déjà vue.
            taille_prefixe = TAILLE_NGRAMME_ANTI_REPETITION - 1
            if len(sequence_ids) >= taille_prefixe:
                prefixe = sequence_ids[-taille_prefixe:]
                derniere_position = len(sequence_ids) - TAILLE_NGRAMME_ANTI_REPETITION + 1
                for position in range(max(0, derniere_position)):
                    candidat = sequence_ids[position : position + taille_prefixe]
                    if candidat == prefixe:
                        deja_vu = sequence_ids[position + taille_prefixe]
                        logits[deja_vu] = float("-inf")

            probabilites = F.softmax(logits, dim=-1)
            if not torch.isfinite(probabilites).all() or probabilites.sum().item() == 0:
                probabilites = F.softmax(modele(entree)[0, -1].float() / TEMPERATURE, dim=-1)
            prochain = torch.multinomial(probabilites, num_samples=1).item()

        ids_generes.append(prochain)
        sequence_ids.append(prochain)
        prochain_tensor = torch.tensor(
            [[prochain]],
            dtype=torch.long,
            device=appareil,
        )
        contexte = torch.cat([contexte, prochain_tensor], dim=1)

        if etape % 2 == 0:
            ui.animer_saut(etape // 2)

    ui.manger_carotte()

    return (
        tokenizer.decoder(ids_generes),
        min(len(ids_prompt), taille_contexte),
        coupes,
        inconnus,
    )


def actualiser_stats(transmis=0, coupes=0, inconnus=0):
    texte = construire_prompt()
    nombre_tokens = len(tokenizer.encoder(texte.lower()))
    ui.set_stats(
        conversation=nombre_tokens,
        transmitted=transmis,
        clipped=coupes,
        unknown=inconnus,
    )


actualiser_stats()
derniere_stats = (0, 0, 0)

try:
    while True:
        message = ui.demander_message().strip()

        if message.lower() == "/quitter":
            sauvegarder_conversation()
            ui.set_status("conversation sauvegardée")
            break

        if message.lower() == "/stats":
            actualiser_stats(*derniere_stats)
            ui.set_status("statistiques actualisées")
            continue

        if message.lower() == "/prompt":
            prompt = construire_prompt()
            ids_prompt = tokenizer.encoder(prompt.lower())
            ids_transmis = ids_prompt[-taille_contexte:]
            texte_transmis = tokenizer.decoder(ids_transmis)
            coupes = max(0, len(ids_prompt) - taille_contexte)

            ui.set_messages(messages + [{
                "role": "debug",
                "content": (
                    "Le modèle reçoit le suffixe ci-dessous. Les étiquettes "
                    "system/user/assistant sont du texte ordinaire pour ce "
                    "mini-modèle.\n\n"
                    f"{texte_transmis!r}\n\n"
                    f"Caractères-tokens transmis : {len(ids_transmis)} / "
                    f"{taille_contexte}. Coupés avant cette fenêtre : {coupes}."
                ),
            }])
            ui.set_status("inspection du prompt")
            continue

        if message.lower() == "/reset":
            messages = nouveaux_messages()
            sauvegarder_conversation()
            ui.set_messages(messages)
            derniere_stats = (0, 0, 0)
            actualiser_stats()
            ui.prete()
            continue

        if not message:
            continue

        messages.append({"role": "user", "content": message})
        sauvegarder_conversation()
        ui.set_messages(messages)

        reponse, transmis, coupes, inconnus = repondre(construire_prompt())

        messages.append({"role": "assistant", "content": reponse})
        sauvegarder_conversation()
        ui.set_messages(messages)

        derniere_stats = (transmis, coupes, inconnus)
        actualiser_stats(*derniere_stats)
        ui.prete()
finally:
    ui.stop()
