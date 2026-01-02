from __future__ import annotations

import random
from typing import Callable, Sequence


def percentile_interval(values: Sequence[float], *, alpha: float = 0.05) -> tuple[float, float]:
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    xs = sorted(values)
    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    def q(p: float) -> float:
        # Linear interpolation between closest ranks.
        n = len(xs)
        pos = p * (n - 1)
        i = int(pos)
        frac = pos - i
        if i + 1 < n:
            return xs[i] * (1 - frac) + xs[i + 1] * frac
        return xs[i]

    return q(lo_q), q(hi_q)


def bootstrap_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    statistic: Callable[[list[str], list[str]], float],
    n_resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[tuple[float, float], list[float]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have same length")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be > 0")

    rng = random.Random(seed)
    n = len(y_true)
    stats: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        stats.append(statistic(yt, yp))

    return percentile_interval(stats, alpha=alpha), stats
