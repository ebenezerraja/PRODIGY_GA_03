# PRODIGY_GA_03 — Text Generation with Markov Chains

## What this task is about
A **Markov chain** is a statistical model built on one assumption: the
probability of the next token (word or character) depends *only* on the
current "state" — the last `N` tokens — and not on anything further back.
This is the **Markov property**, and `N` is called the **order** of the
chain.

There's no neural network, no training loop, no gradient descent. The
"model" is literally just a table: for every state seen during training,
keep a list of every token that followed it. Generation is a random walk
through that table.

## How it works
1. **Train**: slide a window of size `order` across the text. For each
   window, record what word/character came immediately after it.
2. **Generate**: start from a known state, randomly pick one of its
   recorded "next" tokens (weighted by how often it occurred), append it,
   slide the window forward by one, and repeat.

## Files
- `markov_chain.py` — `WordMarkovChain` and `CharMarkovChain` classes plus a
  CLI.
- `sample_corpus.txt` — a short demo text to train on (swap in your own
  `.txt` file — a book, your notes, song lyrics you own, etc. — the bigger
  the corpus, the better the output).

## Running it
```bash
pip install -r requirements.txt   # no external deps actually needed —
                                   # this task only uses Python's stdlib
python markov_chain.py --corpus sample_corpus.txt --mode word --order 2 --length 60
python markov_chain.py --corpus sample_corpus.txt --mode char --order 6 --length 200
```

## Sample output (order = 1, word-level — more random/creative)
```
Training a body of generative modeling, from simple Markov chains all the
core idea of those windows and transformers much easier to start because
the fundamental goal stays the last few words a weighted die to pick the
same distribution...
```

## Sample output (order = 3, word-level — more coherent, closer to source)
```
Training a Markov chain means walking through a body of text and counting,
for every short window of words, which word tended to follow it. Generation
means starting from one of those windows and repeatedly rolling a weighted
die to pick the next word...
```

## The key insight to mention in your LinkedIn / report
Increasing the order makes output more grammatical but pushes it toward
memorizing the source text; decreasing the order makes output more novel
but more prone to nonsense. This exact coherence-vs-novelty tradeoff
reappears in every later generative model you'll study (RNNs, GPT,
diffusion models) — Markov chains just make it visible with simple counting
instead of millions of learned weights.

## Extending it (optional, for a stronger submission)
- Try training on a much larger corpus (a full novel from Project Gutenberg,
  for example) and compare order 1 vs 2 vs 3 vs 4.
- Add Laplace smoothing so the model never gets "stuck" with zero options.
- Combine word-level generation with simple part-of-speech constraints.
