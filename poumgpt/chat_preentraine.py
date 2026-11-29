import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rich.console import Console

from .terminal_ui import TerminalUI


RACINE_PROJET = Path(__file__).resolve().parent.parent
FICHIER_CONVERSATION = RACINE_PROJET / "conversations" / "conversation_preentrainee.json"
URL_OLLAMA = "http://127.0.0.1:11434"
MODELE_PAR_DEFAUT = "mistral-nemo:latest"
FENETRE_TOKENS = 8192
ESTIMATION_CARACTERES_PAR_TOKEN = 3


def envoyer_json(chemin: str, contenu: dict | None = None) -> dict:
    donnees = None
    entetes = {}
    methode = "GET"
    if contenu is not None:
        donnees = json.dumps(contenu, ensure_ascii=False).encode("utf-8")
        entetes["Content-Type"] = "application/json"
        methode = "POST"

    requete = Request(
        f"{URL_OLLAMA}{chemin}",
        data=donnees,
        headers=entetes,
        method=methode,
    )
    with urlopen(requete, timeout=600) as reponse:
        return json.loads(reponse.read().decode("utf-8"))


def nouveaux_messages():
    return [{
        "role": "system",
        "content": (
            "Tu es PoumGPT, un assistant francophone. Réponds en français, "
            "clairement et naturellement. Si tu ne sais pas, dis-le."
        ),
    }]


def charger_conversation():
    if FICHIER_CONVERSATION.exists():
        with FICHIER_CONVERSATION.open("r", encoding="utf-8") as fichier:
            return json.load(fichier)
    return nouveaux_messages()


def sauvegarder_conversation(messages):
    FICHIER_CONVERSATION.parent.mkdir(parents=True, exist_ok=True)
    temporaire = FICHIER_CONVERSATION.with_suffix(".json.tmp")
    with temporaire.open("w", encoding="utf-8") as fichier:
        json.dump(messages, fichier, ensure_ascii=False, indent=2)
    os.replace(temporaire, FICHIER_CONVERSATION)


def selectionner_messages(messages):
    systeme = next((m for m in messages if m.get("role") == "system"), nouveaux_messages()[0])
    budget = FENETRE_TOKENS * ESTIMATION_CARACTERES_PAR_TOKEN - len(systeme["content"])
    retenus = []
    for message in reversed(messages):
        if message.get("role") not in {"user", "assistant"}:
            continue
        cout = len(message.get("content", "")) + 16
        if cout > budget:
            if not retenus and budget > 0:
                contenu = message.get("content", "")[-budget:]
                retenus.append({"role": message["role"], "content": contenu})
            break
        retenus.append({"role": message["role"], "content": message["content"]})
        budget -= cout
    return [systeme, *reversed(retenus)]


def repondre(modele: str, messages: list[dict]) -> dict:
    return envoyer_json(
        "/api/chat",
        {
            "model": modele,
            "messages": selectionner_messages(messages),
            "stream": False,
            "options": {
                "num_ctx": FENETRE_TOKENS,
                "num_predict": 512,
                "temperature": 0.7,
                "top_p": 0.9,
                "repeat_penalty": 1.08,
            },
        },
    )


def main():
    analyseur = argparse.ArgumentParser(
        description="Lance PoumGPT avec un modèle préentraîné local via Ollama."
    )
    analyseur.add_argument("--model", default=MODELE_PAR_DEFAUT)
    arguments = analyseur.parse_args()
    console = Console()

    try:
        modeles_disponibles = envoyer_json("/api/tags").get("models", [])
    except (URLError, TimeoutError, OSError) as erreur:
        console.print(
            "[bold red]Ollama n'est pas démarré.[/bold red] Ouvre l'application "
            "Ollama ou lance `ollama serve` dans un autre onglet du Terminal."
        )
        console.print(f"Détail : {erreur}")
        return

    if not any(m.get("name", "").startswith(arguments.model) for m in modeles_disponibles):
        console.print(f"[bold red]Modèle absent : {arguments.model}[/bold red]")
        console.print(f"Télécharge-le avec : `ollama pull {arguments.model}`")
        return

    messages = charger_conversation()
    ui = TerminalUI()
    ui.start(
        messages,
        "Ollama / Apple Silicon",
        FENETRE_TOKENS,
        str(FICHIER_CONVERSATION),
        context_unit="tokens",
        model_label=f"{arguments.model} · préentraîné local",
    )
    ui.prete()
    derniers_tokens = (0, 0)

    try:
        while True:
            message = ui.demander_message().strip()

            if message.lower() == "/quitter":
                sauvegarder_conversation(messages)
                ui.set_status("conversation sauvegardée")
                break

            if message.lower() == "/reset":
                messages = nouveaux_messages()
                sauvegarder_conversation(messages)
                ui.set_messages(messages)
                ui.set_stats()
                derniers_tokens = (0, 0)
                ui.prete()
                continue

            if message.lower() == "/stats":
                ui.set_stats(
                    transmitted=derniers_tokens[0],
                    generated=derniers_tokens[1],
                )
                ui.set_status("statistiques actualisées")
                continue

            if message.lower() == "/prompt":
                prompt = selectionner_messages(messages)
                resume = "\n".join(
                    f"{m['role']}: {m['content']}" for m in prompt
                )
                ui.set_messages(messages + [{
                    "role": "debug",
                    "content": (
                        f"Messages avec rôles transmis à Ollama. "
                        f"Environ {len(resume):,} caractères ; limite configurée : "
                        f"{FENETRE_TOKENS:,} tokens. Le nombre exact de tokens "
                        "est renvoyé après la réponse.\n\n"
                        f"{resume[-3000:]}"
                    ),
                }])
                ui.set_status("inspection des messages transmis")
                continue

            if not message:
                continue

            messages.append({"role": "user", "content": message})
            sauvegarder_conversation(messages)
            ui.set_messages(messages)
            ui.set_status("réfléchit…")

            try:
                resultat = repondre(arguments.model, messages)
                reponse = resultat.get("message", {}).get("content", "").strip()
                if not reponse:
                    reponse = "Je n'ai pas réussi à produire une réponse. Réessaie."
                derniers_tokens = (
                    resultat.get("prompt_eval_count", 0),
                    resultat.get("eval_count", 0),
                )
            except (HTTPError, URLError, TimeoutError, OSError) as erreur:
                reponse = f"Erreur Ollama : {erreur}"
                ui.set_status("erreur de communication avec Ollama")

            messages.append({"role": "assistant", "content": reponse})
            sauvegarder_conversation(messages)
            ui.set_messages(messages)
            ui.set_stats(
                transmitted=derniers_tokens[0],
                generated=derniers_tokens[1],
            )
            ui.manger_carotte()
    finally:
        ui.stop()


if __name__ == "__main__":
    main()
