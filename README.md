# PoumGPT

PoumGPT est un projet pédagogique pour comprendre, par petites étapes, comment on construit un modèle de langage depuis une initialisation aléatoire. Le projet privilégie l'observation et l'explication : chaque changement doit être compris, lancé et observé avant de passer au suivant.

## Objectif

Construire progressivement un mini-modèle qui prédit le prochain caractère, puis le rapprocher d'un assistant conversationnel en étudiant les rôles de messages, la fenêtre de contexte, les données de dialogue et l'évaluation.

PoumGPT est une expérience d'apprentissage. Il ne comprend pas les phrases et ne rivalise pas avec Qwen, Ministral ou ChatGPT.

## Architecture du projet

```text
PoumGPT/
├── poumgpt/
│   ├── chat.py        chargement du checkpoint, conversation et génération
│   ├── train.py       boucle d'entraînement et sauvegarde
│   ├── extraire.py    extraction d'un livre du jeu de données
│   ├── modele.py      bloc Transformer et mini-Transformer
│   ├── tokenizer.py   tokenizer caractère par caractère
│   └── terminal_ui.py interface Rich, statistiques et mascotte PoumGPT
├── data/              corpus local, ignoré par Git
├── checkpoints/       poids et état de l'optimiseur, ignorés par Git
├── conversations/     historique JSON du chat, ignoré par Git
├── archive/           anciens scripts et checkpoints, ignorés par Git
├── .venv/             environnement Python local, ignoré par Git
├── requirements.txt
└── README.md
```

## État actuel

- Modèle : un petit Transformer caractère par caractère, initialisé au hasard.
- Taille observée : 62 723 paramètres. « 9B » désigne environ 9 milliards de paramètres ; ce nombre ne mesure pas la fenêtre de contexte.
- Tokenizer : un caractère reconnu vaut un « caractère-token ». Le modèle n'utilise pas encore les tokens de mots ou de sous-mots des grands LLM.
- Contexte : 64 caractères-tokens maximum. Lorsqu'une conversation est plus longue, le code garde son suffixe pour la génération.
- Données : `data/corpus.txt` est l'ancien extrait de démonstration (266 537 caractères à la dernière mesure). Le projet peut aussi extraire jusqu'à 5 millions de caractères dans `data/corpus_5m.txt`. Les textes du jeu de données sont issus d'OCR et peuvent contenir des erreurs.
- Entraînement : `train.py` recharge le checkpoint et l'état de l'optimiseur s'ils existent, puis poursuit l'entraînement.
- Chat : `chat.py` charge les poids et passe en mode évaluation. Les messages du chat ne mettent pas à jour les paramètres.
- Rôles : l'historique JSON contient des rôles `system`, `user` et `assistant`, mais leurs noms sont encore du texte ordinaire pour ce tokenizer.
- Génération : le chat échantillonne les caractères et applique une contrainte anti-répétition. Cela modifie le choix des sorties, pas ce que le modèle a appris.
- Matériel : PyTorch utilise MPS, donc le GPU Apple. Le Neural Engine n'est pas utilisé par cette boucle d'entraînement PyTorch.

## Lancer le projet

Depuis le Terminal :

```bash
cd ~/Documents/PoumGPT
source .venv/bin/activate
python -m poumgpt.chat
```

Commandes dans le chat : `/prompt` inspecte le texte transmis au modèle, `/stats` affiche les compteurs, `/reset` démarre une nouvelle conversation et `/quitter` ferme le chat.

Continuer l'entraînement sur le corpus local :

```bash
python -m poumgpt.train
```

### Télécharger un corpus plus grand

La source est [PleIAs/French-PD-Books](https://huggingface.co/datasets/PleIAs/French-PD-Books). Sa fiche décrit environ 289 000 livres et un jeu de données d'environ 60,5 Go. Il n'est pas nécessaire de tout télécharger : le script lit les livres en flux et écrit au plus 5 millions de caractères, dans un fichier séparé pour garder l'ancien corpus.

Dans l'environnement virtuel, lancer :

```bash
python -m poumgpt.extraire
```

Le téléchargement demande une connexion Internet et peut prendre du temps. Le plafond peut être changé, par exemple à 10 millions de caractères :

```bash
python -m poumgpt.extraire --max-caracteres 10000000
```

Le fichier par défaut est `data/corpus_5m.txt`. L'entraîner explicitement, en poursuivant le checkpoint actuel :

```bash
python -m poumgpt.train --corpus data/corpus_5m.txt
```

Augmenter le corpus diversifie les exemples possibles, mais ne rend pas à lui seul le modèle plus gros ou conversationnel. Il faut ensuite mesurer la perte sur un texte de validation qu'il n'a pas vu.

Installer les dépendances dans un nouvel environnement Python 3.11 ou ultérieur :

```bash
python -m pip install -r requirements.txt
```

## Prochaines étapes pédagogiques

1. Examiner `/prompt` pour voir quelles parties des messages avec rôles atteignent réellement le modèle.
2. Apprendre à distinguer l'historique complet de la fenêtre de contexte et améliorer la sélection des tours conservés.
3. Séparer des données d'entraînement et de validation, puis suivre la perte de validation pour mesurer les progrès sur du texte non entraîné.
4. Préparer un petit jeu de dialogues adapté et entraîner un checkpoint séparé, afin de comparer la complétion littéraire et le format assistant.
5. Étudier un tokenizer sous-mots et une fenêtre de contexte plus longue. Ces changements modifient le vocabulaire ou la forme du modèle ; garder le checkpoint actuel comme référence.
6. Vérifier explicitement que l'inférence du chat ne change ni les poids ni le checkpoint.
7. Comparer le temps d'entraînement sur MPS et CPU avant d'ajouter du parallélisme. Sur ce Mac, PyTorch entraîne déjà sur le GPU Apple via MPS ; le Neural Engine n'est pas pris en charge par cette boucle. Les étapes de descente de gradient dépendent les unes des autres, donc les répartir naïvement sur plusieurs cœurs ne les accélère pas. Le parallélisme CPU peut être étudié ensuite pour préparer les lots, avec une mesure de temps à l'appui.

## Reprise pour une prochaine session

Lire cette section avant de modifier le code. L'utilisateur apprend en faisant et en observant : expliquer l'idée, effectuer une seule étape, lui faire lancer l'expérience et discuter du résultat avant de poursuivre. Éviter les gros changements inexpliqués.

Point de reprise conseillé : extraire le corpus de 5 millions de caractères avec `python -m poumgpt.extraire`, regarder le nombre de livres et le temps pris, puis entraîner avec `python -m poumgpt.train --corpus data/corpus_5m.txt`. Comparer la perte et les générations avec le petit corpus. Expliquer que MPS utilise le GPU Apple et pourquoi le multithreading CPU n'est pas automatiquement un gain avant de modifier la boucle d'entraînement.

Ne pas versionner `data/corpus.txt`, `checkpoints/*.pth`, `conversations/*.json`, `.venv/` ou `archive/`. Ils sont locaux et déjà exclus par `.gitignore`.
