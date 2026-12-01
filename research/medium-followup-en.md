# I Tried JEPA Again. The Chatbot Did Not Get Better Yet.

*A follow-up to my small experiment with PoumGPT*

**A. Sauhabah**

In my first note, I described an idea: could PoumGPT learn to predict a useful representation of an answer, as well as learn to write the answer token by token?

I have now run a cleaner comparison. The short answer is not dramatic: the JEPA-style objective learned its own prediction task, but it did not measurably improve PoumGPT's held-out answers. In this implementation, it also took longer.

That is still a useful result. It tells me what the next experiment should measure.

## The comparison

I started both runs from the same home-trained checkpoint, used the same French dialogue corpus and tokenizer, and kept whole conversations together when making the train, validation, and test split. Both runs used seed 42 and reached 5,000 update steps. The only intended difference was the training objective:

- **Baseline:** predict the next answer token.
- **JEPA-style:** predict the answer tokens and add a latent prediction loss, weighted by 0.1.

The model has 29.4 million parameters. It was trained on Apple's MPS device. This is a small controlled project experiment, not a reproduction of LLM-JEPA and not a benchmark against commercial models.

## What the numbers say

| Measure at 5,000 updates | Token prediction only | Token + JEPA | Difference |
|---|---:|---:|---:|
| Validation answer loss | 3.1969 | 3.1975 | +0.0006 |
| Fixed test answer loss | 3.1796 | 3.1803 | +0.0007 |
| JEPA validation loss | — | 0.3557 | — |
| Approximate run time | 4 min 38 sec | 6 min 58 sec | +2 min 20 sec |

Lower answer loss is better. The test difference is only 0.0007, about 0.02% of the baseline loss. That is effectively a tie in this one run, and it slightly favors the baseline. Meanwhile, the JEPA run took about 50% longer. The JEPA loss fell, which means its latent prediction task was learned; that alone did not translate into better answer prediction.

![Paired PoumGPT results at 5,000 updates: response losses are nearly tied, while the JEPA-style run took longer.](figures/jepa-5000-comparison.png)

The generated answers were still repetitive. On the fixed example, both methods repeated “code de données.” A lower training loss or a lower JEPA loss is not the same thing as a useful answer.

## What I can and cannot conclude

I can say that **this version of the JEPA-style objective did not show an answer-quality gain in this comparison**, and it added wall-clock time. I cannot conclude that JEPA never helps language models. This is one seed, one small model, one dialogue dataset, and one implementation. The experiment also did not measure peak memory or electrical energy, so I cannot claim that one method is more energy-efficient.

The comparison is more informative than my first short runs because the split keeps entire conversations together and the same fixed test set is used for both methods. It is still an early experiment. A single seed cannot tell me whether a difference of this size is repeatable.

## The next question: can the extra task earn its cost?

My goal is not to add techniques because they sound advanced. I want to find out whether a model can learn useful behavior with less data, memory, or computation.

So the next comparison should keep the same data and test prompts, use several paired random seeds, and measure **answer quality per unit of compute**. I will record run time and peak memory; for energy, I will need a reliable power measurement rather than guessing from elapsed time. I also want people to rate anonymized answers without knowing which objective produced them.

If the JEPA-style method does not help under those measurements, that is a reason to revise the method or try a different idea—not to hide the result. The important part is to make each experiment answer one question clearly.

## A small piece of the implementation

The extra objective compares a predicted answer representation with one produced by a slowly updated copy of the model. The language-model loss remains in place:

```python
q_repr = representation(modele, q, qlen)
with torch.no_grad():
    a_repr = representation(professeur, a, alen)

prediction = predicteur(q_repr)
perte_jepa = (1 - F.cosine_similarity(
    prediction.float(), a_repr.float(), dim=-1
)).mean()
perte_totale = perte_lm + args.lambda_jepa * perte_jepa
```

Here, `professeur` means the target copy, not a separate pretrained model. The full training implementation and experiment notes are in the [PoumGPT repository](https://github.com/AzipSauhabah/PoumGPT).

## References

- Mahmoud Assran et al. “Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.” CVPR 2023. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243).
- Hai Huang, Yann LeCun, and Randall Balestriero. “LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures.” [arXiv:2509.14252v2](https://arxiv.org/abs/2509.14252v2).
- A. Sauhabah, [PoumGPT code and experiment notes](https://github.com/AzipSauhabah/PoumGPT), including the paired 5,000-update comparison.

**To be continued.**

![Poum, the PoumGPT pixel rabbit](figures/poum-rabbit.png)
