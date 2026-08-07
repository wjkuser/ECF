"""Entropy statistics used by ECF's first-step probe."""

from __future__ import annotations

import math
from typing import Iterable


def weighted_block_mean(entropies: Iterable[float], decay: float = 0.5) -> float:
    values = [float(value) for value in entropies]
    if not values:
        return float("nan")
    weights = [math.exp(-decay * index) for index in range(len(values))]
    return sum(weight * value for weight, value in zip(weights, values)) / sum(weights)
