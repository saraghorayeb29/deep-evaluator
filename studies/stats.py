"""Agreement statistics for yes/no labels, shared by the two studies."""
from itertools import combinations

import numpy as np


def cohens_kappa(first: np.ndarray, second: np.ndarray) -> float:
    """Chance-corrected agreement of two raters on yes/no labels; nan when chance agreement is 1."""
    observed = float((first == second).mean())
    chance = float(first.mean() * second.mean() + (1 - first.mean()) * (1 - second.mean()))
    return float("nan") if chance == 1 else (observed - chance) / (1 - chance)


def mean_pairwise(labels: np.ndarray, statistic) -> float:
    """Mean of a two-rater statistic over every pair of raters; `labels` is indexed by decision, rater."""
    return float(np.mean([statistic(labels[:, a], labels[:, b]) for a, b in combinations(range(labels.shape[1]), 2)]))


def raw_agreement(first: np.ndarray, second: np.ndarray) -> float:
    return float((first == second).mean())


def jaccard(first: np.ndarray, second: np.ndarray) -> float:
    """Share of the items with either label that have both."""
    either = (first | second).sum()
    return float((first & second).sum() / either) if either else float("nan")
