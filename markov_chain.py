"""
PRODIGY_GA_03 - Text Generation with Markov Chains
----------------------------------------------------
Implements a statistical text generator from scratch. A Markov chain models
text generation as a sequence of states (the last N words seen) where the
probability of the next word depends ONLY on the current state. This is the
"memoryless" / Markov property: P(next | history) = P(next | last N words).

Two variants are included:
  - WordMarkovChain : operates on whole words (order = how many previous
    words define a state)
  - CharMarkovChain : operates on individual characters (useful for showing
    how the same idea works at a finer grain, e.g. generating new "words")

Usage:
    python markov_chain.py --corpus sample_corpus.txt --order 2 --length 80
    python markov_chain.py --corpus sample_corpus.txt --mode char --order 5 --length 300
"""

import argparse
import random
import re
from collections import defaultdict


class WordMarkovChain:
    def __init__(self, order: int = 2):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        # state (tuple of `order` words) -> list of possible next words
        self.model = defaultdict(list)
        self.starts = []  # states that began a sentence, used as seeds

    @staticmethod
    def _tokenize(text: str):
        text = re.sub(r"\s+", " ", text).strip()
        return text.split(" ")

    def train(self, text: str):
        words = self._tokenize(text)
        if len(words) <= self.order:
            raise ValueError("Training text is too short for this order.")

        for i in range(len(words) - self.order):
            state = tuple(words[i:i + self.order])
            next_word = words[i + self.order]
            self.model[state].append(next_word)

            # Treat any state whose first word starts with a capital letter
            # (heuristic for "start of sentence") as a valid seed.
            if words[i][0:1].isupper():
                self.starts.append(state)

        if not self.starts:
            self.starts = list(self.model.keys())

    def generate(self, length: int = 50, seed=None) -> str:
        if not self.model:
            raise ValueError("Model has not been trained yet.")

        if seed is not None:
            seed = tuple(seed)
            current = seed if seed in self.model else random.choice(self.starts)
        else:
            current = random.choice(self.starts)

        result = list(current)
        for _ in range(max(0, length - self.order)):
            choices = self.model.get(current)
            if not choices:
                current = random.choice(list(self.model.keys()))
                choices = self.model[current]
            next_word = random.choice(choices)
            result.append(next_word)
            current = tuple(result[-self.order:])

        return " ".join(result)


class CharMarkovChain:
    """Same idea as WordMarkovChain but at the character level."""

    def __init__(self, order: int = 4):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.model = defaultdict(list)
        self.starts = []

    def train(self, text: str):
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= self.order:
            raise ValueError("Training text is too short for this order.")

        for i in range(len(text) - self.order):
            state = text[i:i + self.order]
            next_char = text[i + self.order]
            self.model[state].append(next_char)

        self.starts = list(self.model.keys())

    def generate(self, length: int = 200, seed: str = None) -> str:
        if not self.model:
            raise ValueError("Model has not been trained yet.")

        current = seed if seed and seed in self.model else random.choice(self.starts)
        result = list(current)

        for _ in range(max(0, length - self.order)):
            choices = self.model.get(current)
            if not choices:
                current = random.choice(self.starts)
                choices = self.model[current]
            next_char = random.choice(choices)
            result.append(next_char)
            current = "".join(result[-self.order:])

        return "".join(result)


def main():
    parser = argparse.ArgumentParser(description="Markov chain text generator")
    parser.add_argument("--corpus", type=str, default="sample_corpus.txt",
                         help="Path to a .txt file to train on")
    parser.add_argument("--mode", choices=["word", "char"], default="word",
                         help="Generate at word level or character level")
    parser.add_argument("--order", type=int, default=2,
                         help="Number of previous tokens that define a state")
    parser.add_argument("--length", type=int, default=80,
                         help="Number of tokens (words or chars) to generate")
    parser.add_argument("--seed", type=int, default=None,
                         help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    with open(args.corpus, "r", encoding="utf-8") as f:
        text = f.read()

    if args.mode == "word":
        chain = WordMarkovChain(order=args.order)
        chain.train(text)
        output = chain.generate(length=args.length)
    else:
        chain = CharMarkovChain(order=args.order)
        chain.train(text)
        output = chain.generate(length=args.length)

    print("\n--- Generated text ---\n")
    print(output)
    print("\n----------------------\n")


if __name__ == "__main__":
    main()
