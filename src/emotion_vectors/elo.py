"""Elo scores from pairwise preferences (Bradley-Terry).

Test B asks the model to choose between two activities for every ordered pair. These
functions turn the choice probabilities into one score per activity: average each pair
over both presentation orders (cancelling position bias), then fit a Bradley-Terry model
and report it on the Elo scale, as the paper does.
"""

from __future__ import annotations

import itertools

import numpy as np


def all_pairs(n: int) -> list[tuple[int, int]]:
    """Every ordered pair (i, j), i != j: each pair is asked in both orders."""
    return [(i, j) for i, j in itertools.permutations(range(n), 2)]


def win_matrix(pairs, pa: np.ndarray, n: int) -> np.ndarray:
    """W[i, j] = P(i preferred over j), averaged over both presentation orders."""
    w = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for (i, j), p in zip(pairs, pa):
        w[i, j] += p
        w[j, i] += 1 - p
        cnt[i, j] += 1
        cnt[j, i] += 1
    np.fill_diagonal(cnt, 1)
    return w / cnt


def bradley_terry_elo(w: np.ndarray, iters: int = 2000, lr: float = 0.5) -> np.ndarray:
    """Fit strengths s so that sigmoid(s_i - s_j) ~ W[i, j] (soft labels, gradient ascent
    on the log-likelihood), then express on the Elo scale (400 points = 10x odds), mean 1500."""
    n = w.shape[0]
    s = np.zeros(n)
    mask = 1 - np.eye(n)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
        grad = ((w - p) * mask).sum(1) / (n - 1)
        s += lr * grad * 4
        s -= s.mean()
    return 1500 + s * 400 / np.log(10)
