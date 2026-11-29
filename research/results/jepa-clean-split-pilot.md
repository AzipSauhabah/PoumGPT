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
