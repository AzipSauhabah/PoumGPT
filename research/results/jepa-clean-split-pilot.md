# PoumGPT: paired JEPA pilot with conversation-level validation

Date: 2026-11-29

## Question

Does adding the JEPA-style latent prediction objective improve dialogue fine-tuning over next-token training alone?

## Setup

- Same base checkpoint for every run: `checkpoints/gpt_30m_wikipedia.pth` (29,447,168 parameters).
- Same dialogue corpus and tokenizer: `data/dialogues_2m.txt` and `data/tokenizer_mix.json`.
- For each seed, classic and JEPA runs use the same conversation-level train/validation split and sampling order.
- Three paired seeds: 42, 43, 44.
- 500 update steps per run, batch size 4, AdamW learning rate 1e-5.
- JEPA coefficient `lambda=0.1`; teacher EMA `0.995`.
- Apple MPS; greedy decoding for the displayed examples.
- Validation loss is measured on up to 128 held-out response examples. The validation conversations change across seeds.

## Results

| Seed | Classic response loss | JEPA response loss | JEPA minus classic | JEPA validation loss, before → after |
|---:|---:|---:|---:|---:|
| 42 | 3.6370 | 3.6384 | +0.0014 | 0.9869 → 0.3307 |
| 43 | 3.6969 | 3.6945 | −0.0024 | 1.0414 → 0.2705 |
| 44 | 3.7747 | 3.7748 | +0.0001 | 0.9904 → 0.2687 |
| **Mean** | **3.7029** | **3.7026** | **−0.0003** | — |

Each classic run took about 26 seconds; each JEPA run took about 42 seconds. In all runs the auxiliary JEPA objective improved, but the response-loss difference was negligible and changed sign across seeds.

Greedy samples remained repetitive and incoherent. Examples included “Les produits de la ville…” (seed 43, both methods) and “Les mots sont des mots de la phrase” (seed 44, JEPA). The chatbot did not show a reliable qualitative improvement.

## Interpretation

This pilot does **not** show that JEPA improves PoumGPT's answers. It shows that the model can learn the auxiliary representation-prediction objective without a measurable improvement in next-token validation loss or generated response quality. JEPA also took about 16 seconds longer per 500-step run on this setup.

These are small debugging experiments, not scientific evidence: only three seeds, 500 steps, one dialogue dataset, a small validation sample, and greedy samples inspected by the project author. The validation conversations are paired within each seed but are not one fixed test set shared across all seeds.

## Next test

Keep one conversation-level test split fixed across every seed and method. Then compare the methods from the exact same base checkpoint on that split, and evaluate a fixed prompt set with anonymized outputs before changing the model or the objective. This separates a real answer-quality change from small fluctuations in token loss.

## Follow-up: larger dialogue corpus and fixed test split

The next controlled run used a five-times larger French Instruct extract. The extractor now stops before a conversation that would cross the character limit, so the final record is not cut in half. The resulting `data/dialogues_10m.txt` contains 9,992,186 characters, 7,904 response pairs, and 7,878 unique conversation hashes.

Partitions are now stable across objective and random seed: a conversation-content SHA-256 hash assigns each whole conversation to an 80% train, 10% validation, or 10% test group. The corpus SHA-256 is `eb530d9773ca639f53082804bfb45a194f69c78434a0b728a687c289b23c5763`. The generated split manifest is `data/dialogues_10m.txt.split.json`. All three seeds use the same 6,313 train pairs, 811 validation pairs, and 780 test pairs. The final reported test loss uses the first 128 fixed test pairs and is measured once after training.

| Seed | Classic validation | JEPA validation | Classic test | JEPA test | JEPA minus classic test |
|---:|---:|---:|---:|---:|---:|
| 42 | 3.7309 | 3.7307 | 3.6590 | 3.6587 | −0.0003 |
| 43 | 3.7254 | 3.7264 | 3.6586 | 3.6556 | −0.0030 |
| 44 | 3.7266 | 3.7252 | 3.6620 | 3.6623 | +0.0003 |
| **Mean** | **3.7276** | **3.7274** | **3.6599** | **3.6589** | **−0.0010** |

The test-loss difference is still tiny and changes sign across seeds. JEPA reduced its own validation loss to about 0.28, but generated responses remained incoherent. For the common held-out logic question, one run began “Il y a deux x_10, x_10 est un x_10”; another repeated a similarly malformed rule. More dialogue text and a stable split made the comparison cleaner, but did not make this 29M-parameter model a useful chatbot.

The new code also writes the corpus fingerprint and split membership manifest, and refuses to resume a checkpoint trained with another corpus hash or seed. This prevents silently mixing runs that are no longer comparable.

The corpus can be recreated with:

```bash
python -m poumgpt.extraire_dialogues --max-caracteres 10000000 --sortie data/dialogues_10m.txt
```

Then run each paired experiment (changing the objective and seed) with:

```bash
python -m poumgpt.finetune_jepa --objectif classique --corpus data/dialogues_10m.txt --graine 42 --etapes 500 --checkpoint /tmp/poumgpt_classique_s42.pth
python -m poumgpt.finetune_jepa --objectif jepa --corpus data/dialogues_10m.txt --graine 42 --etapes 500 --checkpoint /tmp/poumgpt_jepa_s42.pth
```

The split tests run with `python -m unittest discover -s tests -v`.

## Longer classical dialogue fine-tuning control

To check whether the 500-step runs were simply too short, the classical objective was continued on the same 10-million-character corpus and the same fixed split. Starting from the same base model and seed 42:

| Total update steps | Validation response loss | Fixed test response loss | Generated response |
|---:|---:|---:|---|
| 500 | 3.7309 | 3.6590 | Repeated malformed rule using `x_10` |
| 2,000 | 3.4099 | 3.3072 | Repeated malformed rule using `x_14` |
| 5,000 | 3.2147 | 3.0698 | Repeated malformed rule using `x_15` |

The 2,000-step run started from the base checkpoint. The 5,000-step run resumed from that checkpoint and retained its AdamW state. The evaluation set did not change. The training loss fell on held-out text, but the generated answer still failed to solve the logic question and repeated itself. This shows measurable progress in next-token prediction, not a reliable improvement in assistant behavior. The 5,000-step result is a classical baseline; JEPA has not yet been run for 5,000 steps.

This result argues against changing architecture or increasing the JEPA weight before checking the dialogue targets. A sample audit found that the 10M-character corpus mixes ordinary explanations with symbolic logic questions and some visibly noisy answers (for example, a fruit-counting answer mistranslates “buckets” as “breasts”). The next useful experiment is to inspect and filter the dialogue examples, then test a cleaner, smaller SFT set against this recorded baseline.

## Next step

Have a human compare anonymized outputs for the same fixed test prompts. If both methods remain equally poor, the next improvement should target dialogue learning and evaluation rather than increasing the JEPA weight. A longer training run can then be tested while keeping this test set untouched.


## Correction: conversation boundaries and complete answers

A provenance-preserving re-extraction of the same 10-million-character sample exposed a data-reader bug. The plain-text file has no unambiguous record separator: `

` separates conversations, but it also appears inside assistant answers. The old `lire_paires()` split on every blank line.

The metadata sidecar now records each serialized conversation's character length and SHA-256, plus its Hugging Face `source`, `author`, and `style`. Using those lengths to recover the exact records shows that 2,089 of 7,946 conversations (26.3%) contain an internal blank-line paragraph break. Together, their text after the first such break totals 3,970,674 characters. The old reader produced 7,904 pairs; the boundary-aware reader produces 8,013 response pairs because some records contain multiple assistant turns. The corrected stable split contains 6,431 train, 782 validation, and 800 test pairs (6,370 / 778 / 798 conversations).

This means the earlier 500-, 2,000-, and 5,000-step dialogue results trained on incomplete or mis-segmented targets. Keep them as historical observations, but do not compare their losses directly with a run on complete conversation records. The old generated answer examples also did not represent full multi-paragraph answers.

### Short paired rerun after the boundary fix

Both runs used the same base checkpoint, tokenizer, corpus bytes, seed 42, conversation split, batch size, and 500 updates. Only the auxiliary objective changed.

| Objective | Validation response loss, before → after | Test response loss | JEPA validation loss | Duration |
|---|---:|---:|---:|---:|
| Next-token only | 4.4219 → 3.7483 | 3.7567 | — | 21 s |
| Next-token + JEPA (λ = 0.1) | 4.4219 → 3.7493 | 3.7586 | 0.9770 → 0.4203 | 35 s |

At 500 updates, JEPA again improves its own latent objective but gives no response-loss gain; the test difference is +0.0019 against JEPA. This is a short diagnostic run, not a broad conclusion. Both generated outputs still repeat phrases. The BPE chat now loads the fine-tuned GPT checkpoint explicitly; the older `poumgpt.chat` still belongs to the character-level model.

The BPE chat can load either fine-tuned checkpoint; the final 5,000-update command is recorded below.

### Reproduction

Create a provenance sidecar without replacing the earlier corpus:

```bash
python -m poumgpt.extraire_dialogues --max-caracteres 10000000 --sortie data/dialogues_10m_auditable.txt
```

This creates `data/dialogues_10m_auditable.txt.metadata.jsonl`. When that sidecar exists, the fine-tuning reader verifies each record's length and hash before parsing it, so blank lines inside answers no longer mark a conversation boundary. The corrected 500-step runs used:

```bash
python -m poumgpt.finetune_jepa --objectif classique --corpus data/dialogues_10m_auditable.txt --tokenizer data/tokenizer_mix.json --base checkpoints/gpt_30m_wikipedia.pth --checkpoint checkpoints/dialogue_full_s42_classique_500.pth --graine 42 --etapes 500 --frequence-sauvegarde 500
python -m poumgpt.finetune_jepa --objectif jepa --corpus data/dialogues_10m_auditable.txt --tokenizer data/tokenizer_mix.json --base checkpoints/gpt_30m_wikipedia.pth --checkpoint checkpoints/dialogue_full_s42_jepa_500.pth --graine 42 --etapes 500 --frequence-sauvegarde 500 --lambda-jepa 0.1
```

The next research step is to curate a source-aware subset and create a small, fixed set of prompts with human-reviewed reference answers. The metadata audit found that labels alone are not quality labels: for example, one `chatbot/chatbot` logic-inference answer is malformed, while sampled examples from several other sources are readable. Therefore, do not filter on `author=human` alone; judge representative examples by source and task before training again.


## Corrected corpus: paired 5,000-update continuation

The two 500-update checkpoints above were resumed on the same fixed split until each reached 5,000 total updates. The AdamW states were retained. The process was restarted with seed 42, so dropout random-number state was reinitialized at the resume boundary; these are paired practical runs, not bit-for-bit continuations of uninterrupted jobs.

| Objective | Validation response loss at 5,000 | Fixed test response loss | Change vs. classical test | JEPA validation loss | Total wall time, approximate |
|---|---:|---:|---:|---:|---:|
| Next-token only | 3.1969 | 3.1796 | — | — | 4m 38s |
| Next-token + JEPA (λ = 0.1) | 3.1975 | 3.1803 | +0.0007 | 0.3557 | 6m 58s |

The response losses are essentially tied; the test difference slightly favors next-token-only training. The JEPA objective improves its own latent metric but does not improve the measured response loss. Both greedy test generations still repeat the phrase “code de données.” Lower token loss therefore does not yet mean a useful answer. The next experiment should improve and evaluate the dialogue targets, not scale up this auxiliary loss.

Launch the 5,000-update classical checkpoint in the BPE chat with:

```bash
python -m poumgpt.chat_bpe --checkpoint checkpoints/dialogue_full_s42_classique_5000.pth
```

Use `/reset` before comparing prompts so old greetings and generated answers do not occupy the context window.


## Decoding sanity check: low temperature and repetition

The user observed the generated phrase “Le chien est un chien qui est un chien” at temperature 0.2. An exact search in the 10M-character corpus found no occurrence of that sentence or of “le chien est un chien”; the individual words occur, so the phrase is consistent with token-by-token recombination rather than exact phrase retrieval.

With the same 5,000-update checkpoint, prompt `ça va ?`, and fixed seed on CPU, temperature 0.2 produced “Je suis désolé.” while temperature 0.8 produced “Afin d'accéder à un ordinateur, il existe un algorithme de l'atmosphère.” This one-prompt comparison shows that sampling changes the continuation; neither answer demonstrates that the model understood the question. For this checkpoint, lowering temperature can make a high-probability loop more likely, so it should not be presented as a quality fix.

A configurable no-repeat BPE-ngram mask was added to the chat as a decoding experiment. On three fixed-seed `bonjour` samples at temperature 0.8, the size-3 mask did not change the generated text. It can block an exact repeated three-token continuation when one occurs, but it does not add meaning or factual knowledge. We therefore record it as a presentation heuristic, not a model-quality result.

A final paired decoding check used the same 5,000-update classical and JEPA checkpoints, a fresh `bonjour` prompt, temperature 0.8, top-k 40, the size-3 no-repeat mask, a 50-token limit, and the same sampling seed. Both produced the identical continuation: “Afin d'appeler une personne, une personne ne peut pas se connecter. Lorsque l'autre est plus facile, il est important de créer des images sur un site Web. …” This is one prompt only, but it agrees with the held-out losses: JEPA did not visibly improve this response.

## Human-authored subset experiment

The French Instruct card says `author` marks whether a record was written by a human or chatbot, while `style` describes answer style; it also notes that some source data was translated from English with the ChatGPT API ([dataset card](https://huggingface.co/datasets/angeluriot/french_instruct)). These are provenance annotations, not correctness labels.

The new reproducible filter kept all records with `author=human` and retained their metadata: 2,470 conversations, 2,472 response turns, and 2,899,970 characters. The fixed split has 1,994 train, 241 validation, and 237 test response turns. A sample audit still found weak examples, so this filter is an experiment rather than a claim that human authorship guarantees quality.

Two 2,000-update classical runs used this exact subset, seed 42, and the same tokenizer and optimizer settings. Only the pretraining checkpoint changed:

| Base checkpoint | Validation response loss before → after | Test response loss | Generated test answer |
|---|---:|---:|---|
| `gpt_30m_wikipedia.pth` | 4.4541 → 3.9287 | 3.8274 | “Il y a un peu de temps, mais il y a un peu de temps.” |
| `gpt_30m_mix.pth` | 4.4851 → 3.9657 | 3.8921 | “Il y a beaucoup de choses…” repeated |

On the three same-seed chat prompts (`bonjour`, `ça va ?`, `Quel âge as-tu ?`), neither checkpoint produced a relevant answer; both often began with unrelated generic text. The human-authored subset and the mixed pretraining checkpoint therefore did not make PoumGPT substantially more conversational. This negative result rules out a simple provenance filter or base-checkpoint swap as the next fix. The next step is human quality review of a small instruction set, followed by a fixed prompt comparison, before spending more compute.

Recreate the subset with:

```bash
python -m poumgpt.filtrer_dialogues --auteur human --style all --sortie data/dialogues_human_authored.txt
```

## Small dialogue curation pass

On 2026-12-01, a 27-pair review batch sampled from nine sources was assessed at the user's request. Twenty pairs were retained and seven rejected for errors, unsupported claims, dated or noisy content, or poor response quality. Several retained answers were edited to fix clear factual mistakes or remove irrelevant detail. The review CSV and resulting corpus are local files under `data/`, which is ignored by Git.

This was an AI-assisted editorial pass, not an independent expert or human annotation. The corpus metadata records `revue_par=assistant_ia` and `revue_humaine=false`; these examples should not be described as human preference data. No fine-tuning or model evaluation has been run on this 20-pair corpus. At this size, training would mainly risk memorization, so it is a curated pilot set, not evidence that PoumGPT has improved.

## Follow-up: 100-candidate dialogue curation and tiny training pilot

A second local batch sampled 100 first-turn pairs from the existing human-authored subset, stratified across nine sources. After AI-assisted review, 52 were retained and 48 rejected; 23 retained answers were edited for clear errors, ambiguity, or relevance. Together with batch 01, the local reviewed corpus contains 72 pairs from 127 candidates (55 rejected). The CSVs and derived text are ignored by Git; the committed code and this report contain no dialogue text. This remains AI-assisted curation, not an independent human quality annotation.

A single 100-update classical fine-tuning pilot used the 29,447,168-parameter Wikipedia checkpoint, MPS, seed 42, batch size 4, and learning rate 1e-5. The stable hash split contained 55 training, 12 validation, and 5 test pairs.

| Measure | Before | After 100 updates |
|---|---:|---:|
| Validation response loss (12 examples) | 4.6711 | 4.1430 |
| Test response loss (5 examples) | 4.7924 | 4.4915 |
| Training token loss (last logged batch) | — | 3.6921 |

The held-out losses decreased, but each evaluation set is tiny. On the fixed cancellation-letter test prompt, the base model generated a numeric repetition and the tuned model repeated “les deux mois de mars”; neither answered the request. This is not evidence of a useful chatbot improvement. It is consistent with the model shifting toward the small curated sample without learning a robust response skill. We should expand and independently review the data before any larger run, and keep judging generated answers alongside token loss.

Reproduce the short run with:

```bash
python -m poumgpt.finetune_jepa --objectif classique --corpus data/dialogues_curated_72.txt --base checkpoints/gpt_30m_wikipedia.pth --tokenizer data/tokenizer_mix.json --checkpoint checkpoints/dialogue_curated_72_classique_s42_pilot.pth --graine 42 --etapes 100 --frequence-sauvegarde 100 --taille-lot 4
```
