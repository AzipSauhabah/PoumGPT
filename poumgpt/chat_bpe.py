"""Chat interactif de PoumGPT pour les checkpoints GPT BPE fine-tunés."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .appareil import choisir_appareil
from .gpt_bpe import GPTBPE
from .terminal_ui import TerminalUI


RACINE = Path(__file__).resolve().parent.parent
FICHIER_CONVERSATION = RACINE / "conversations" / "conversation_bpe.json"


def charger_messages(chemin: Path):
    if chemin.is_file():
        return json.loads(chemin.read_text(encoding="utf-8"))
    return [{"role": "system", "content": "Tu es PoumGPT, un assistant."}]


def sauvegarder_messages(chemin: Path, messages):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(chemin.suffix + ".tmp")
    temporaire.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporaire.replace(chemin)


def construire_prompt(messages):
    lignes = [f"{m['role']}: {m['content']}" for m in messages]
    lignes.append("assistant:")
    return "\n".join(lignes)


def repondre(modele, tokenizer, prompt, appareil, contexte, bos, eos, maximum, temperature, top_k, ui, no_repeat_ngram_size=3):
    tous_ids = tokenizer.encode(prompt).ids
    place_reponse = max(min(maximum, contexte - 2), contexte // 2)
    place_prompt = max(1, contexte - place_reponse - 1)
    ids_prompt = tous_ids[-place_prompt:]
    ids = [bos] + ids_prompt
    ids_generes = []
    inconnus = tokenizer.token_to_id("[UNK]")
    nombre_inconnus = sum(token == inconnus for token in ids_prompt) if inconnus is not None else 0
    ui_stats = (len(tous_ids), len(ids_prompt), max(0, len(tous_ids) - len(ids_prompt)), nombre_inconnus)

    modele.eval()
    with torch.no_grad():
        for etape in range(maximum):
            entree = torch.tensor([ids[-contexte:]], dtype=torch.long, device=appareil)
            logits, _ = modele(entree)
            logits = logits[0, -1].float() / temperature
            # Empêche EOS de couper une réponse après un simple espace ou saut de ligne.
            if etape < min(4, maximum):
                logits[eos] = float("-inf")
            if no_repeat_ngram_size >= 2 and len(ids_generes) >= no_repeat_ngram_size - 1:
                prefixe = ids_generes[-(no_repeat_ngram_size - 1):]
                interdits = set()
                fin = len(ids_generes) - no_repeat_ngram_size + 1
                for debut in range(max(0, fin)):
                    if ids_generes[debut:debut + no_repeat_ngram_size - 1] == prefixe:
                        interdits.add(ids_generes[debut + no_repeat_ngram_size - 1])
                if interdits:
                    logits[list(interdits)] = float("-inf")
            if top_k > 0:
                seuil = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                logits[logits < seuil] = float("-inf")
            prochain = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
            if prochain == eos:
                break
            ids.append(prochain)
            ids_generes.append(prochain)
            if etape % 3 == 0:
                ui.animer_saut(etape // 3)

    ui.manger_carotte()
    return tokenizer.decode(ids_generes).strip(), ui_stats


def main():
    analyseur = argparse.ArgumentParser(description="Lance le chat avec un checkpoint GPT BPE.")
    analyseur.add_argument("--checkpoint", type=Path, required=True)
    analyseur.add_argument("--tokenizer", type=Path, default=RACINE / "data" / "tokenizer_mix.json")
    analyseur.add_argument("--conversation", type=Path, default=FICHIER_CONVERSATION)
    analyseur.add_argument("--maximum", type=int, default=80)
    analyseur.add_argument("--temperature", type=float, default=0.8)
    analyseur.add_argument("--top-k", type=int, default=40)
    analyseur.add_argument("--no-repeat-ngram-size", type=int, default=3)
    args = analyseur.parse_args()
    if args.maximum <= 0 or args.temperature <= 0 or args.top_k < 0 or args.no_repeat_ngram_size < 0:
        raise ValueError("maximum et temperature doivent être positifs; top-k et n-gram ne peuvent pas être négatifs.")
    if not args.checkpoint.is_file() or not args.tokenizer.is_file():
        raise FileNotFoundError("Le checkpoint ou le tokenizer demandé est introuvable.")

    appareil = choisir_appareil()
    sauvegarde = torch.load(args.checkpoint, map_location=appareil, weights_only=False)
    modele = GPTBPE(**sauvegarde["configuration"]).to(appareil)
    modele.load_state_dict(sauvegarde["model_state_dict"])
    modele.eval()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    bos, eos = tokenizer.token_to_id("[BOS]"), tokenizer.token_to_id("[EOS]")
    if bos is None or eos is None:
        raise ValueError("Le tokenizer doit contenir [BOS] et [EOS].")

    messages = charger_messages(args.conversation)
    contexte = sauvegarde["configuration"]["contexte"]
    ui = TerminalUI()
    ui.start(messages, str(appareil), contexte, str(args.conversation), context_unit="tokens BPE")
    ui.prete()
    derniere_stats = (0, 0, 0, 0)

    def actualiser_stats():
        prompt = construire_prompt(messages)
        ui.set_stats(
            conversation=len(tokenizer.encode(prompt).ids),
            transmitted=derniere_stats[1],
            clipped=derniere_stats[2],
            unknown=derniere_stats[3],
        )

    actualiser_stats()
    try:
        while True:
            message = ui.demander_message().strip()
            commande = message.lower()
            if commande in {"/quitter", "quitter"}:
                sauvegarder_messages(args.conversation, messages)
                ui.set_status("conversation sauvegardée")
                break
            if commande == "/reset":
                messages = [{"role": "system", "content": "Tu es PoumGPT, un assistant."}]
                derniere_stats = (0, 0, 0, 0)
                sauvegarder_messages(args.conversation, messages)
                ui.set_messages(messages)
                actualiser_stats()
                ui.prete()
                continue
            if commande == "/stats":
                actualiser_stats()
                ui.set_status("statistiques actualisées")
                continue
            if commande == "/prompt":
                tous_ids = tokenizer.encode(construire_prompt(messages)).ids
                limite = max(1, contexte - max(min(args.maximum, contexte - 2), contexte // 2) - 1)
                transmis = tous_ids[-limite:]
                ui.set_messages(messages + [{
                    "role": "debug",
                    "content": (
                        "Le GPT BPE reçoit ces tokens de texte. Les rôles sont du texte ordinaire; "
                        "le modèle apprend leur motif dans les exemples.\n\n"
                        + tokenizer.decode(transmis)
                        + f"\n\nTokens transmis : {len(transmis)} / {contexte}; écartés : {max(0, len(tous_ids)-len(transmis))}."
                    ),
                }])
                ui.set_status("inspection du prompt")
                continue
            if not message:
                continue
            messages.append({"role": "user", "content": message})
            sauvegarder_messages(args.conversation, messages)
            ui.set_messages(messages)
            prompt = construire_prompt(messages)
            reponse, derniere_stats = repondre(
                modele, tokenizer, prompt, appareil, contexte, bos, eos,
                args.maximum, args.temperature, args.top_k, ui, args.no_repeat_ngram_size,
            )
            messages.append({"role": "assistant", "content": reponse})
            sauvegarder_messages(args.conversation, messages)
            ui.set_messages(messages)
            actualiser_stats()
            ui.prete()
    finally:
        ui.stop()


if __name__ == "__main__":
    main()
