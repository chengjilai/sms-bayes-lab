from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FitResult:
    classes: tuple[str, ...]
    class_log_prior: dict[str, float]
    token_log_prob: dict[str, dict[str, float]]  # class -> token -> log P(token|class)
    unknown_token_log_prob: dict[str, float]  # class -> log P(UNK|class)


class MultinomialNaiveBayes:
    def __init__(self, *, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        self.alpha = float(alpha)
        self._fit: FitResult | None = None

    def fit(self, docs: Iterable[tuple[str, Counter[str]]]) -> "MultinomialNaiveBayes":
        class_doc_count: Counter[str] = Counter()
        class_token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        vocab: set[str] = set()

        n_docs = 0
        for label, bow in docs:
            n_docs += 1
            class_doc_count[label] += 1
            class_token_counts[label].update(bow)
            vocab.update(bow.keys())

        if n_docs == 0:
            raise ValueError("No training documents")

        classes = tuple(sorted(class_doc_count.keys()))
        class_log_prior = {
            c: math.log(class_doc_count[c] / n_docs) for c in classes
        }

        vocab_size = len(vocab)
        token_log_prob: dict[str, dict[str, float]] = {}
        unknown_token_log_prob: dict[str, float] = {}

        for c in classes:
            token_counts = class_token_counts[c]
            total = sum(token_counts.values())
            denom = total + self.alpha * vocab_size
            token_log_prob[c] = {
                t: math.log((token_counts[t] + self.alpha) / denom) for t in vocab
            }
            unknown_token_log_prob[c] = math.log(self.alpha / denom)

        self._fit = FitResult(
            classes=classes,
            class_log_prior=class_log_prior,
            token_log_prob=token_log_prob,
            unknown_token_log_prob=unknown_token_log_prob,
        )
        return self

    def predict(self, bow: Counter[str]) -> str:
        scores = self.predict_log_proba(bow)
        return max(scores.items(), key=lambda kv: kv[1])[0]

    def predict_log_proba(self, bow: Counter[str]) -> dict[str, float]:
        if self._fit is None:
            raise RuntimeError("Model is not fit")

        scores: dict[str, float] = {}
        for c in self._fit.classes:
            s = self._fit.class_log_prior[c]
            tok_lp = self._fit.token_log_prob[c]
            unk_lp = self._fit.unknown_token_log_prob[c]
            for t, k in bow.items():
                s += k * tok_lp.get(t, unk_lp)
            scores[c] = s
        return scores
