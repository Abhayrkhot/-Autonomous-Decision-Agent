"""Ranking and summary metrics for the evaluation harnesses (tested in tests/)."""

import math
import random


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    gains = [relevant.get(doc, 0) for doc in ranked[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    best = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))
    return dcg / best if best else 0.0


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    wanted = {doc for doc, gain in relevant.items() if gain > 0}
    return len(wanted & set(ranked[:k])) / len(wanted) if wanted else 0.0


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    for rank, doc in enumerate(ranked[:k], start=1):
        if relevant.get(doc, 0) > 0:
            return 1 / rank
    return 0.0


def percentile(values: list[float], q: float) -> float | None:
    """Inclusive linear-interpolation percentile (numpy's default); None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_ci(
    values: list[float], samples: int = 2000, seed: int = 7, level: float = 0.95
) -> tuple[float, float] | None:
    """Percentile bootstrap confidence interval of the mean."""
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples)
    )
    tail = (1 - level) / 2
    return means[int(tail * samples)], means[
        min(samples - 1, int((1 - tail) * samples))
    ]


def paired_bootstrap_p(
    a: list[float], b: list[float], samples: int = 5000, seed: int = 7
) -> float:
    """Two-sided p-value that mean(a) - mean(b) is zero, by paired bootstrap."""
    if len(a) != len(b) or not a:
        raise ValueError("Paired samples must be nonempty and the same length")
    rng = random.Random(seed)
    differences = [x - y for x, y in zip(a, b, strict=True)]
    observed = sum(differences) / len(differences)
    centered = [d - observed for d in differences]
    extreme = sum(
        abs(sum(rng.choices(centered, k=len(centered))) / len(centered))
        >= abs(observed)
        for _ in range(samples)
    )
    return (extreme + 1) / (samples + 1)
