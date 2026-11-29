# PoumGPT

Copyright © 2026 A. Sauhabah.

PoumGPT est un projet pédagogique pour comprendre, par petites étapes, comment on construit un modèle de langage depuis une initialisation aléatoire. L'objectif à terme est de construire un modèle de plusieurs milliards de paramètres, sans partir des poids d'un autre modèle. Le projet privilégie l'observation et l'explication : chaque changement doit être compris, lancé et observé avant de passer au suivant.

## Objectif

Construire progressivement un mini-modèle qui prédit le prochain caractère, puis le rapprocher d'un assistant conversationnel en étudiant les rôles de messages, la fenêtre de contexte, les données de dialogue et l'évaluation.

PoumGPT est une expérience d'apprentissage. Les petits checkpoints actuels ne comprennent pas encore les phrases et ne rivalisent pas avec Qwen, Ministral ou ChatGPT ; la cible multi-milliards est un objectif de construction et d'apprentissage à long terme.

## Architecture du projet

```text
PoumGPT/
├── poumgpt/
│   ├── chat.py        chargement du checkpoint, conversation et génération
│   ├── train.py       boucle d'entraînement et sauvegarde
│   ├── extraire.py    extraction d'un livre du jeu de données
│   ├── extraire_mix.py mélange borné de sources Hugging Face en streaming
│   ├── evaluer_bpe.py  évaluation comparable de checkpoints sur le même texte
│   ├── finetune_jepa.py comparaison du fine-tuning dialogue classique et latent
│   ├── pretrain_bpe.py préentraînement GPT BPE, réglage de taille et estimation mémoire
│   ├── gpt_bpe.py     architecture GPT causale écrite avec les briques PyTorch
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
4. **Calculer une prédiction causale.** Le Transformer possède 4 blocs, 4 têtes d'attention, une largeur de 256 et une fenêtre de 256 tokens. L'attention causale empêche chaque position de regarder les tokens qui viennent après elle. Chaque bloc combine attention, résidus, normalisation et un réseau feed-forward. L'embedding des tokens sert aussi de matrice de sortie. L'attention passe par `scaled_dot_product_attention`, qui laisse PyTorch choisir le noyau disponible sur l'appareil au lieu de matérialiser nous-mêmes la matrice complète des scores.
5. **Mesurer l'erreur et apprendre.** La fonction de perte est l'entropie croisée entre les distributions prédites et le vrai prochain token. La rétropropagation calcule l'effet de cette erreur sur les poids ; AdamW les ajuste. À l'étape zéro, les poids du nouveau modèle sont initialisés au hasard. Les identifiants du corpus sont stockés en entiers 32 bits (au lieu de 64) et les lots seuls sont convertis pour l'embedding. MPS exécute les opérations du modèle sur le GPU Apple.
6. **Vérifier et sauvegarder.** Toutes les 250 étapes, le programme mesure la perte sur des fenêtres d'entraînement et de validation, puis sauvegarde poids et état de l'optimiseur dans `checkpoints/gpt_bpe.pth`. Une perte qui baisse signifie que le prochain token est mieux prédit sur ces textes ; cela ne prouve pas encore que le modèle sache répondre à une question.

### Quel processeur exécute les calculs ?

`poumgpt/appareil.py` choisit automatiquement CUDA, puis MPS, puis CPU. Sur le Mac M5 Max, PyTorch ne trouve pas CUDA et choisit MPS. MPS est le backend Metal de PyTorch pour le GPU Apple. Les 48 Go sont de la mémoire unifiée partagée par le CPU et le GPU, pas 48 Go de VRAM distincte. Les 30,8 millions d'identifiants du corpus utilisent maintenant environ 117 Mio en `int32`, contre environ 235 Mio en `int64`. Sur MPS, ils restent côté GPU après un transfert unique ; sur CUDA, ils restent en RAM CPU et seuls les mini-lots sont transférés. La lecture du fichier et la tokenisation se font encore côté CPU ; les calculs lourds du Transformer se font sur le GPU.

Je n'ai pas accès au PC distant. Pour connaître son GPU et sa VRAM, lancer `nvidia-smi` dans PowerShell ou un terminal Linux. Il faudra créer un environnement Python séparé sur ce PC, installer la version PyTorch CUDA correspondant à son système et vérifier `torch.cuda.is_available()`. Utiliser le sélecteur officiel PyTorch pour obtenir la bonne commande : [installation locale PyTorch](https://pytorch.org/get-started/locally/). Les dossiers `data/` et `checkpoints/` sont ignorés par Git ; pour reprendre l'entraînement sur une autre machine, y copier `corpus_100m.txt`, `tokenizer_bpe.json` et `gpt_bpe.pth`. Le code sélectionnera alors CUDA sur le PC ou MPS sur le Mac.

### Mélanger des corpus Hugging Face

Le script `poumgpt.extraire_mix` lit en flux, sans télécharger les jeux entiers, quatre sources françaises : [FineWeb-2, configuration fra_Latn](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), [French-PD-Books](https://huggingface.co/datasets/PleIAs/French-PD-Books), [French-Science-Commons](https://huggingface.co/datasets/PleIAs/French-Science-Commons) et [Wikipédia français](https://huggingface.co/datasets/wikimedia/wikipedia). Le sous-ensemble Wikipédia est le dump `20231101.fr`, composé d'articles nettoyés avec un champ titre et texte. Son contenu est annoncé sous CC-BY-SA 3.0 et GFDL : il faut respecter les obligations d'attribution et de partage à l'identique. FineWeb-2 vient de CommonCrawl et sa fiche indique ODC-By ; le jeu scientifique contient des pages OCR avec licences et conditions par document. Le script ne prend pour celui-ci que les entrées françaises sous CC0, CC-BY, CC-BY-SA ou Licence Ouverte et sans condition additionnelle dans `terms`. Les livres sont du domaine public selon leur fiche. Les sources ont des limites : bruit du web, erreurs OCR et licences à respecter.

Pour une première expérience bornée, extraire jusqu'à 5 millions de caractères par source (20 millions au total avec les quatre sources) :

```bash
python -m poumgpt.extraire_mix --quota-par-source 5000000
```

Le corpus apparaît dans `data/corpus_mix_20m.txt`; le fichier `.sources.json` garde les sources, licences et volumes réels. Le mode streaming évite de demander les jeux complets, mais Hugging Face transfère tout de même les fragments nécessaires à la lecture. Cette taille sert à comparer le pipeline, pas à entraîner complètement un modèle de plusieurs milliards de paramètres.

Un premier échantillon est déjà présent localement dans `data/corpus_mix_30m.txt` : 10 millions de caractères par source, soit 30 millions au total et 9 682 888 tokens avec le tokenizer BPE actuel. Les données sous `data/` sont ignorées par Git ; pour les récupérer sur une autre machine, relancer la commande d'extraction.

Pour ajouter Wikipédia au mélange existant et obtenir `data/corpus_mix_40m.txt` :

```bash
python -m poumgpt.extraire_mix --sources fineweb2 livres science wikipedia --quota-par-source 10000000
```

Pour comparer l'effet de cette source, le même tokenizer BPE de base peut être gardé et les poids réinitialisés dans un checkpoint neuf. On conserve ainsi le vocabulaire de 8 000 tokens et l'architecture de 29,4 millions de paramètres ; seul le corpus d'entraînement s'agrandit de 10 millions de caractères. La validation porte sur le corpus de chaque expérience, donc ses pertes ne sont pas un test strictement identique ; on compare aussi les générations et la tendance des pertes.

```bash
python -m poumgpt.pretrain_bpe --corpus data/corpus_mix_40m.txt --tokenizer data/tokenizer_mix.json --checkpoint checkpoints/gpt_30m_wikipedia.pth --largeur 512 --blocs 8 --tetes 8 --contexte 256 --etapes 5000
```

Pour une comparaison plus directe, extraire un million de caractères Wikipédia **après** les dix millions utilisés dans l'entraînement, puis évaluer les deux checkpoints sur ce même échantillon tenu à l'écart :

```bash
python -m poumgpt.extraire_mix --sources wikipedia --debut-caracteres-par-source 10000000 --quota-par-source 1000000 --sortie data/wikipedia_validation_1m.txt
python -m poumgpt.evaluer_bpe --corpus data/wikipedia_validation_1m.txt --checkpoints checkpoints/gpt_30m_mix.pth checkpoints/gpt_30m_wikipedia.pth
```

`evaluer_bpe` tokenise une seule fois avec le tokenizer partagé et calcule l'entropie croisée moyenne sur les mêmes suites de tokens pour chaque checkpoint. Une perte plus basse sur ce texte inédit indique une meilleure prédiction de ce type d'articles ; elle ne mesure pas toutes les capacités du modèle.

Résultat de cette comparaison, après 5 000 étapes depuis des poids aléatoires dans les deux cas : sur **295 730 tokens Wikipédia tenus à l'écart**, `gpt_30m_mix.pth` (livres, web et science) obtient une perte de **4,5230**, tandis que `gpt_30m_wikipedia.pth` (avec Wikipédia dans l'entraînement) obtient **4,1261**. L'ajout de Wikipédia améliore donc la prédiction sur cet échantillon encyclopédique précis. Cette mesure ne prouve pas une amélioration équivalente sur les livres, le web ou le dialogue ; il faudra évaluer ces domaines séparément.

Pour entraîner un **nouveau petit checkpoint depuis zéro** sur ce mélange, sans toucher au checkpoint actuel :

```bash
python -m poumgpt.pretrain_bpe --corpus data/corpus_mix_20m.txt --tokenizer data/tokenizer_mix.json --checkpoint checkpoints/gpt_mix_5m.pth --recommencer --etapes 5000
```

### Choisir et estimer la taille du modèle

La largeur et le nombre de blocs sont maintenant réglables. Avant d'allouer de la mémoire, `--estimation-seule` calcule le nombre de paramètres sans créer le réseau ni charger le corpus. Exemple d'une architecture d'environ 1,02 milliard de paramètres avec un vocabulaire de 8 000 tokens :

```bash
python -m poumgpt.pretrain_bpe --estimation-seule --largeur 2048 --blocs 20 --tetes 16 --contexte 256
```

Cette commande est une estimation, **pas une recommandation de lancer l'entraînement sur le Mac**. Avec FP32 et AdamW, un milliard de paramètres demande déjà environ 15 Gio pour les seuls poids, gradients et états de l'optimiseur ; il faut ajouter les activations, les lots et les tampons MPS. En outre, les quelque 30,8 millions de tokens BPE du corpus actuel sont très loin des dizaines de milliards de tokens nécessaires pour entraîner complètement un modèle de cette taille. La règle de calcul Chinchilla est un repère empirique, pas une loi universelle : elle montre que paramètres et données doivent croître ensemble.

À titre de repère, le modèle actuel fait environ 5,27 millions de paramètres. Le chemin pédagogique vers la cible est : mesurer ce modèle, créer un checkpoint séparé de quelques dizaines de millions de paramètres, apprendre à lire les coûts mémoire et calcul, puis augmenter architecture et corpus ensemble, en ajoutant les optimisations après mesure. Les paramètres du checkpoint existant ne changent pas quand on passe les options `--largeur`, `--blocs`, `--tetes` ou `--contexte` ; une architecture différente nécessite un checkpoint distinct et une initialisation depuis zéro.

### Optimisations inspirées des travaux récents

- **Attention économe en mémoire.** Nous utilisons maintenant l'API SDPA de PyTorch. Elle garde la même formule d'attention causale, mais laisse PyTorch choisir un noyau adapté au matériel. L'idée générale rejoint les travaux sur FlashAttention, qui réduisent les lectures et écritures de mémoire intermédiaire. La variante FlashAttention-3 du papier vise les GPU NVIDIA Hopper ; nous ne prétendons pas la faire tourner sur MPS. PyTorch documente ses implémentations disponibles selon les appareils.
- **Stockage du corpus.** Les identifiants BPE tiennent en `int32` ; cela divise par deux leur stockage comparé à `int64`. Seuls les mini-lots sont convertis en indices `int64` avant l'embedding.
- **Compression du contexte chez DeepSeek.** Le rapport DeepSeek-V4.1-Flash (2026) décrit CSA2, qui réutilise des caches clé-valeur entre couches, et un cache FP4 ; ses gains ciblent les contextes jusqu'à un million de tokens. Cela compresse l'état conservé pendant la génération, pas le corpus d'entraînement. Notre chat n'a pas encore de cache clé-valeur et n'utilise que 256 tokens de contexte, donc ce gain serait prématuré ici. MLA dans V3/V4 cible aussi principalement ce cache d'inférence.
- **MoE.** DeepSeek active seulement une partie de ses experts pour chaque token, ce qui peut diminuer le calcul par token. Les poids de tous les experts doivent toutefois être disponibles ; un MoE ne fait pas tenir automatiquement un gros modèle en mémoire pendant l'entraînement sur un Mac. On conserve un réseau dense compréhensible avant de tenter une version MoE.
- **Précision FP8.** DeepSeek-V3 rapporte un entraînement FP8 sur matériel adapté. Ce n'est pas un réglage à activer aveuglément sur MPS ; on conserve FP32 tant que la précision et la vitesse de la configuration locale n'ont pas été mesurées.
- **Muon.** Un travail de 2025 rapporte des gains de calcul par rapport à AdamW sur des modèles et tailles de lots testés. C'est une piste à comparer plus tard sur le même modèle, le même corpus, les mêmes lots et le même budget d'étapes ; ce résultat n'assure pas un gain sur MPS.

Sources de recherche et documentation primaire : [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969), [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), [Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), [FlashAttention-3](https://arxiv.org/abs/2407.08608), [API SDPA de PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Expérience de dialogue inspirée de LLM-JEPA

L'article [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252v2) (Hai Huang, Yann LeCun et Randall Balestriero, version 2) combine la perte de prédiction du prochain token avec une perte qui rapproche une représentation prédite de la représentation d'une autre vue du même contenu. Il utilise notamment des paires texte/code et question/réponse. Le modèle conserve donc son objectif génératif; dans leur étude, supprimer cet objectif mène à des sorties vides. Leurs expériences comprennent plusieurs modèles, plusieurs tâches et cinq graines aléatoires.

Notre script `poumgpt.finetune_jepa` propose une adaptation expérimentale pour PoumGPT, pas une reproduction exacte de leur code : à partir du checkpoint de langage que nous avons entraîné nous-mêmes depuis une initialisation aléatoire, il apprend sur des dialogues français. La perte classique apprend à générer les tokens de la réponse à partir de la question. La variante JEPA ajoute une deuxième tâche : résumer la question en vecteur, puis prédire le vecteur de la réponse avec un petit prédicteur; une copie lente du GPT sert de cible mobile. La génération reste entraînée par entropie croisée. Cette variante (cible EMA et prédicteur MLP) est notre hypothèse à mesurer, pas une innovation déjà démontrée ni une affirmation de priorité scientifique. Le prompt d'un tour contient l'historique précédent de sa conversation.

Les deux runs doivent partir du même checkpoint, du même tokenizer, des mêmes dialogues, de la même graine et des mêmes réglages. Ils écrivent dans des checkpoints distincts et ne modifient pas le modèle de base :

```bash
python -m poumgpt.finetune_jepa --objectif classique --checkpoint checkpoints/dialogue_classique_s42.pth --graine 42 --etapes 500
python -m poumgpt.finetune_jepa --objectif jepa --checkpoint checkpoints/dialogue_jepa_s42.pth --graine 42 --etapes 500
```

Le programme répartit des conversations entières, avec une graine fixe, entre entraînement et validation afin qu'aucun tour de la même conversation ne se retrouve des deux côtés. Il imprime la perte de génération sur des réponses gardées en validation, la perte JEPA, le temps, puis une réponse générée à un contexte tenu à l'écart. Pour une comparaison sérieuse, répéter ensuite chaque condition avec les mêmes cinq graines (82, 23, 37, 84, 4), comparer les résultats appariés et ajouter une évaluation à l'aveugle par des personnes. Une baisse de perte ou un seul exemple réussi ne suffit pas à conclure que le chatbot répond mieux. Le prochain test à discuter est la stabilité et le coût mémoire/temps de cette variante, puis la qualité réelle des réponses.

Les premiers runs de débogage avaient réparti les paires de tours plutôt que les conversations. Ils donnaient une perte validation des réponses de 3,5290 (classique), 3,5292 (JEPA, lambda 0,1) et 3,5344 (JEPA, lambda 1), en 26, 39 et 38 secondes respectivement. Comme des tours d'une même conversation pouvaient alors se retrouver dans les deux partitions, ces chiffres sont conservés comme résultats préliminaires de mise au point et exclus de toute conclusion scientifique. Il faut refaire la comparaison avec la séparation corrigée.

Le corpus de dialogue local vient de [French Instruct](https://huggingface.co/datasets/angeluriot/french_instruct), qui signale que la collection mélange des sources et contient aussi des réponses générées par des chatbots. Avant toute publication, conserver le détail des données utilisées, vérifier les licences des sources sous-jacentes et rapporter cette limite; le champ MIT affiché sur la fiche ne règle pas à lui seul les droits de chaque texte agrégé.

### Piste de recherche, sans revendiquer une nouveauté d'avance

Question expérimentale : **sur un petit GPT français initialisé au hasard puis préentraîné sur du texte, l'alignement latent question→réponse avec cible EMA améliore-t-il les réponses de dialogue par rapport au fine-tuning classique, à données et budget comparables ?** D'abord reproduire les deux conditions; ensuite, si l'effet est stable, isoler un facteur à la fois (cible EMA contre cible directe, poids de la perte JEPA, ou proportion de lots JEPA) et chercher les travaux les plus proches avant de parler d'innovation. L'article LLM-JEPA a déjà étudié LLM-JEPA sur plusieurs tâches, y compris des benchmarks QA; notre contribution éventuelle devrait donc être une différence méthodologique précise, des résultats reproductibles et une limite clairement annoncée.

arXiv demande des contributions scientifiques adaptées à une évaluation et applique une modération; une première soumission ou une nouvelle catégorie peut demander un parrainage. C'est un dépôt public de prépublication, pas une validation par les pairs. Un billet Medium peut raconter l'apprentissage et les résultats honnêtement, mais ne remplace pas une expérience reproductible. Voir les [règles de soumission arXiv](https://info.arxiv.org/help/submit/index.html) et la [procédure de parrainage](https://info.arxiv.org/help/endorsement.html).

### État du run depuis zéro

Le checkpoint `checkpoints/gpt_bpe.pth` a été préentraîné pendant **25 000 étapes** sur le corpus de livres. Le dernier résultat partagé était une perte train de **3,939** et validation de **3,372**. L'exemple généré contient des enchaînements plus proches du français, mais le sens reste instable. C'est une complétion de textes littéraires, pas encore un assistant conversationnel.

Les grands modèles gardent souvent un objectif de préentraînement apparenté, mais l'ensemble est beaucoup plus vaste : plus de paramètres, de données, de calcul et de filtrage, puis du post-entraînement sur des exemples de consignes et des préférences. Le rapport public de GPT‑4 le décrit comme un Transformer entraîné à prédire le prochain token, puis aligné par post-entraînement ; il précise aussi que de nombreux détails d'architecture restent non publiés. Claude Code est un agent de programmation qui entoure Claude d'outils et de gestion de contexte : [rapport GPT‑4](https://cdn.openai.com/papers/gpt-4.pdf), [présentation d'Anthropic sur Claude Code](https://www.anthropic.com/research/claude-code-best-practices).

## Reprise pour une prochaine session

Lire cette section avant de modifier le code. L'utilisateur apprend en faisant et en observant : expliquer l'idée, effectuer une seule étape, lui faire lancer l'expérience et discuter du résultat avant de poursuivre. Éviter les gros changements inexpliqués.

Point de reprise conseillé : l'objectif final est que l'utilisateur construise lui-même un modèle de plusieurs milliards de paramètres depuis zéro, en comprenant chaque composant. Le GPT BPE a été initialisé au hasard puis préentraîné sur des corpus de livres, web, science et Wikipédia; le meilleur checkpoint de travail est `checkpoints/gpt_30m_wikipedia.pth`, ignoré par Git. Le projet explore maintenant une amélioration du chatbot avec une perte latente inspirée de LLM-JEPA. Le prototype `poumgpt.finetune_jepa` compare la perte de génération seule à cette perte plus JEPA, sur `data/dialogues_2m.txt` et `data/tokenizer_mix.json`, à partir du checkpoint maison. Les tout premiers runs à 500 étapes (classique 3,5290; JEPA lambda 0,1 : 3,5292; lambda 1 : 3,5344) utilisaient un split par tour et sont seulement des essais de débogage, pas des résultats scientifiques. Le code répartit maintenant les conversations entières entre apprentissage et validation et conserve l'historique des tours dans le prompt. Prochaine étape : refaire le baseline classique et JEPA avec mêmes graine, checkpoint, corpus et budget; comparer pertes de réponse, temps et sorties. Si un effet apparaît, répéter avec plusieurs graines, ajouter une évaluation humaine à l'aveugle et comparer à la méthode exacte de l'article avant toute revendication de nouveauté. Ne pas lancer un long entraînement à la place de l'utilisateur; expliquer chaque étape et attendre ses résultats.

Ne pas versionner `data/corpus.txt`, `checkpoints/*.pth`, `conversations/*.json`, `.venv/` ou `archive/`. Ils sont locaux et déjà exclus par `.gitignore`.
