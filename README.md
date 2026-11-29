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
- Taille observée : environ 75 011 paramètres après l'extension de la fenêtre. « 9B » désigne environ 9 milliards de paramètres ; ce nombre ne mesure pas la fenêtre de contexte.
- Tokenizer : un caractère reconnu vaut un « caractère-token ». Le modèle n'utilise pas encore les tokens de mots ou de sous-mots des grands LLM.
- Contexte : 256 caractères-tokens maximum. Lorsqu'une conversation est plus longue, le code garde son suffixe pour la génération. Ce sont des caractères, pas les tokens de mots ou sous-mots d'un LLM.
- Données : `data/corpus.txt` est l'ancien extrait de démonstration (266 537 caractères à la dernière mesure). Le projet peut aussi extraire jusqu'à 5 millions de caractères dans `data/corpus_5m.txt`. Les textes du jeu de données sont issus d'OCR et peuvent contenir des erreurs.
- Entraînement : `train.py` recharge le checkpoint et l'état de l'optimiseur s'ils existent, puis poursuit l'entraînement.
- Chat : `chat.py` charge les poids et passe en mode évaluation. Les messages du chat ne mettent pas à jour les paramètres.
- Rôles : l'historique JSON contient des rôles `system`, `user` et `assistant`, mais leurs noms sont encore du texte ordinaire pour ce tokenizer.
- Génération : le chat échantillonne les caractères et applique une contrainte anti-répétition. Cela modifie le choix des sorties, pas ce que le modèle a appris.
- Matériel : PyTorch utilise MPS, donc le GPU Apple. Le Neural Engine n'est pas utilisé par cette boucle d'entraînement PyTorch.
- Dialogue : une étape séparée peut extraire des exemples français « user/assistant » du jeu [French Instruct](https://huggingface.co/datasets/angeluriot/french_instruct), puis entraîner le même modèle sur ces échanges. Ce corpus indique une licence MIT, mais mélange des sources humaines et générées, dont des traductions ; les réponses restent expérimentales.
- Résultat observé : après l'ajustement sur les livres et 2 millions de caractères de dialogues, le test « Bonjour, comment vas-tu ? » produit encore une suite incohérente. L'apprentissage du format de dialogue n'est donc pas encore une capacité de réponse fiable.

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

### Lui apprendre le format question-réponse

Une fenêtre plus grande lui permet de voir davantage de texte ; elle ne lui apprend pas à répondre. Extraire séparément jusqu'à 2 millions de caractères de dialogues d'entraînement :

```bash
python -m poumgpt.extraire_dialogues
```

Puis faire un ajustement léger sur les dialogues. Le script garde les poids et prolonge l'embedding positionnel de 64 à 256 caractères ; quand la forme du modèle change, il réinitialise l'état de l'optimiseur, pas les poids appris :

```bash
python -m poumgpt.train --corpus data/dialogues_2m.txt --etapes 1000 --taux-apprentissage 0.0003 --reinitialiser-optimiseur
```

Cette expérience doit apprendre des régularités de dialogue, pas le raisonnement général. Le petit modèle peut produire des réponses mieux formatées sans devenir un assistant fiable.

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

## Préentraîner un GPT BPE depuis zéro

Le mini-Transformer caractère précédent est une première expérience de préentraînement depuis une initialisation aléatoire. Il n'a que 75 011 paramètres et son vocabulaire est rudimentaire. Le programme `poumgpt.pretrain_bpe` constitue une expérience séparée : tokenizer BPE entraîné sur le corpus, nouveau Transformer de 4 blocs et 5 millions de paramètres, puis prédiction du token suivant. Aucun poids de Qwen, Mistral ou autre modèle n'est importé.

Installer la nouvelle dépendance puis extraire 100 millions de caractères (environ 100 Mo de texte) du corpus PleIAs, en gardant les petits fichiers existants :

```bash
python -m pip install -r requirements.txt
python -m poumgpt.extraire --max-caracteres 100000000 --sortie data/corpus_100m.txt
```

Le préentraînement par défaut exécute 5 000 étapes sur MPS quand il est disponible. Il sauvegarde le modèle BPE dans un nouveau checkpoint et affiche la perte d'entraînement, la perte de validation et un exemple de génération :

```bash
python -m poumgpt.pretrain_bpe --corpus data/corpus_100m.txt
```

Si la commande s'interrompt, la relancer reprend le checkpoint. `--recommencer` entraîne de nouveau le tokenizer et repart avec des poids aléatoires. Ce petit modèle sert à apprendre le pipeline ; 5 millions de paramètres ne donnent pas la capacité d'un modèle de plusieurs milliards, et les livres ne lui enseignent pas encore à suivre des consignes.

### Algorithme de préentraînement, étape par étape

Le nouveau run n'utilise pour l'instant **qu'un seul corpus** : `data/corpus_100m.txt`, extrait de PleIAs/French-PD-Books. Le fichier fait 100 millions de caractères, environ 98 Mo en UTF-8. Il ne mélange pas encore plusieurs corpus, et n'utilise pas les dialogues extraits pour l'ancienne expérience caractère.

1. **Apprendre le tokenizer.** `tokenizers` apprend un vocabulaire BPE de 8 000 entrées sur le texte : il regroupe les octets fréquents en morceaux réutilisables (lettres, terminaisons, mots fréquents). Le vocabulaire est appris sur ce corpus, pas copié d'un autre modèle.
2. **Transformer le texte en nombres.** Chaque morceau devient un identifiant. Le fichier donne environ 30,8 millions de tokens BPE. Le code réserve les derniers 2 % des identifiants pour suivre une perte de validation ; les poids ne sont entraînés que sur les premiers 98 %. Le tokenizer est appris avant cette séparation et voit donc tout le fichier ; la validation est tenue à l'écart des poids du GPT, mais pas strictement inconnue du tokenizer.
3. **Échantillonner des exemples.** À chaque étape, le code choisit 16 fenêtres de 257 identifiants dans la partie entraînement. Pour chaque fenêtre, `x` contient les 256 premiers tokens et `y` les mêmes tokens décalés d'un cran. Exemple : `x = [A, B, C]`, `y = [B, C, D]`.
4. **Calculer une prédiction causale.** Le Transformer possède 4 blocs, 4 têtes d'attention, une largeur de 256 et une fenêtre de 256 tokens. Le masque causal empêche chaque position de regarder les tokens qui viennent après elle. Chaque bloc combine attention, résidus, normalisation et un réseau feed-forward. L'embedding des tokens sert aussi de matrice de sortie.
5. **Mesurer l'erreur et apprendre.** La fonction de perte est l'entropie croisée entre les distributions prédites et le vrai prochain token. La rétropropagation calcule l'effet de cette erreur sur les poids ; AdamW les ajuste. À l'étape zéro, les poids du nouveau modèle sont initialisés au hasard. MPS exécute les opérations du modèle sur le GPU Apple.
6. **Vérifier et sauvegarder.** Toutes les 250 étapes, le programme mesure la perte sur des fenêtres d'entraînement et de validation, puis sauvegarde poids et état de l'optimiseur dans `checkpoints/gpt_bpe.pth`. Une perte qui baisse signifie que le prochain token est mieux prédit sur ces textes ; cela ne prouve pas encore que le modèle sache répondre à une question.

### Quel processeur exécute les calculs ?

`poumgpt/appareil.py` choisit automatiquement CUDA, puis MPS, puis CPU. Sur le Mac M5 Max, PyTorch ne trouve pas CUDA et choisit MPS. Les 48 Go sont de la mémoire unifiée partagée par le CPU et le GPU Apple, pas 48 Go de VRAM distincte. Sur un PC NVIDIA, si PyTorch a été installé avec le support CUDA, `torch.cuda.is_available()` devient vrai et le modèle ainsi que chaque lot sont envoyés sur la carte avec `.to("cuda")`. La lecture du fichier et la tokenisation se font encore côté CPU ; les calculs lourds du Transformer se font sur le GPU.

Je n'ai pas accès au PC distant. Pour connaître son GPU et sa VRAM, lancer `nvidia-smi` dans PowerShell ou un terminal Linux. Il faudra créer un environnement Python séparé sur ce PC, installer la version PyTorch CUDA correspondant à son système et vérifier `torch.cuda.is_available()`. Utiliser le sélecteur officiel PyTorch pour obtenir la bonne commande : [installation locale PyTorch](https://pytorch.org/get-started/locally/). Les dossiers `data/` et `checkpoints/` sont ignorés par Git ; pour reprendre l'entraînement sur une autre machine, y copier `corpus_100m.txt`, `tokenizer_bpe.json` et `gpt_bpe.pth`. Le code sélectionnera alors CUDA sur le PC ou MPS sur le Mac.

Pour plusieurs corpus, la prochaine évolution sera de construire un mélange explicite — par exemple livres, encyclopédies et code — avec une proportion définie pour chacun. Il faudra l'indiquer dans ce README, car le choix et le poids de chaque source changent ce que le modèle apprend.

### État du run depuis zéro

Le checkpoint `checkpoints/gpt_bpe.pth` a été préentraîné pendant **20 000 étapes** sur ce seul corpus. La perte observée sur les fenêtres de validation est passée d'environ **9,03 avant apprentissage à 3,44** à l'étape 20 000. Une génération commence par « Il était une fois la nature que la loi ne laissait pas… » : elle contient des enchaînements plus proches du français que le mini-modèle caractère, mais le sens reste instable. C'est une complétion de textes littéraires, pas encore un assistant conversationnel.

Les grands modèles gardent souvent un objectif de préentraînement apparenté, mais l'ensemble est beaucoup plus vaste : plus de paramètres, de données, de calcul et de filtrage, puis du post-entraînement sur des exemples de consignes et des préférences. Le rapport public de GPT‑4 le décrit comme un Transformer entraîné à prédire le prochain token, puis aligné par post-entraînement ; il précise aussi que de nombreux détails d'architecture restent non publiés. Claude Code est un agent de programmation qui entoure Claude d'outils et de gestion de contexte : [rapport GPT‑4](https://cdn.openai.com/papers/gpt-4.pdf), [présentation d'Anthropic sur Claude Code](https://www.anthropic.com/research/claude-code-best-practices).

## Reprise pour une prochaine session

Lire cette section avant de modifier le code. L'utilisateur apprend en faisant et en observant : expliquer l'idée, effectuer une seule étape, lui faire lancer l'expérience et discuter du résultat avant de poursuivre. Éviter les gros changements inexpliqués.

Point de reprise conseillé : l'objectif est de préentraîner un modèle propre depuis zéro, sans charger de poids préentraînés externes. Le GPT BPE a atteint 20 000 étapes sur un seul corpus littéraire ; le checkpoint local est ignoré par Git. Prochaine étape possible : mesurer sur d'autres textes français jamais vus, puis ajouter d'autres corpus avec une proportion contrôlée et comparer l'effet sur validation et génération. L'ajustement sur dialogues viendra séparément après le préentraînement, si l'on veut qu'il suive des questions. L'utilisateur veut comprendre et constater chaque étape ; expliquer le résultat avant de proposer la suivante.

Ne pas versionner `data/corpus.txt`, `checkpoints/*.pth`, `conversations/*.json`, `.venv/` ou `archive/`. Ils sont locaux et déjà exclus par `.gitignore`.
