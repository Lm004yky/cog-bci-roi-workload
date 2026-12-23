"""One-way repeated-measures ANOVA with Greenhouse-Geisser correction: returns F and p."""
import numpy as np
from scipy import stats


def rm(Y):
    n, k = Y.shape
    g = Y.mean()
    a = n * ((Y.mean(0) - g) ** 2).sum()
    e = ((Y - g) ** 2).sum() - a - k * ((Y.mean(1) - g) ** 2).sum()
    F = (a / (k - 1)) / (e / ((k - 1) * (n - 1)))
    H = np.eye(k) - 1 / k
    M = H @ np.cov(Y.T) @ H
    eps = np.trace(M) ** 2 / ((k - 1) * (M ** 2).sum())
    return F, stats.f.sf(F, (k - 1) * eps, (k - 1) * (n - 1) * eps)
