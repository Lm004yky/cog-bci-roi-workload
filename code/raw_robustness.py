"""Robustness of the two main results: participant subsets and leave-one-out.
Usage: python raw_robustness.py RESULTS_DIR"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from raw_ratio_stats import rm

D = pd.read_csv(Path(sys.argv[1]) / 'raw_features.csv')
L = ['Low', 'Medium', 'High']
ADDED = [f'sub-{i}' for i in (18, 19, 20, 21, 22, 23, 24, 28)]  # added after the first 20 participants
D['w'] = D.kept * D.seconds
D['log'] = D.clean_parietal_alpha - D.clean_frontal_beta
D['raw'] = np.exp(D['log'])


def matb(c):
    return D[D.task == 'MATB'].groupby(['subject', 'level'])[c].mean().unstack()[L]


def shift(c):
    """Medium ratio with Flanker minus without it, tasks weighted by kept recording time."""
    def pooled(d):
        x = d.assign(v=d[c] * d.w).groupby('subject')[['v', 'w']].sum()
        return x.v / x.w
    m = D[D.level == 'Medium']
    return pooled(m) - pooled(m[m.task != 'Flanker'])


def p_of(x):
    return stats.ttest_1samp(x, 0)[1]


S = sorted(D.subject.unique())
SETS = {'all': S, 'first 20': [s for s in S if s not in ADDED], 'added 8': ADDED,
        'without 25 and 28': [s for s in S if s not in ('sub-25', 'sub-28')]}
THETA = {'total theta': matb('clean_frontal_theta'), 'theta above 1/f': matb('clean_frontal_theta_excess')}
SHIFT = {c: shift(c) for c in ('log', 'raw')}
for name, k in SETS.items():
    print(f'\n{name} (n = {len(k)})')
    for n, P in THETA.items():
        print(f'  MATB-II {n}: F = {rm(P.loc[k].values)[0]:.2f}, p = {rm(P.loc[k].values)[1]:.4f}')
    for c, x in SHIFT.items():
        print(f'  Flanker shift, {c}: {x[k].mean():+.3f}, p = {p_of(x[k]):.4f}')
print('\nLeave one participant out')
for n, P in THETA.items():
    q = [rm(P.drop(s).values)[1] for s in S]
    print(f'  MATB-II {n}: largest p = {max(q):.4f}, above .05 in {sum(v > .05 for v in q)} of {len(S)}')
for c, x in SHIFT.items():
    print(f'  Flanker shift, {c}: largest p = {max(p_of(x.drop(s)) for s in S):.4f}')
print('\nMATB-II theta above 1/f, pairwise')
P = THETA['theta above 1/f']
for a, b in (('Medium', 'Low'), ('High', 'Low'), ('High', 'Medium')):
    x = P[a] - P[b]
    lo, hi = stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x))
    print(f'  {a} - {b}: {100 * np.expm1(x.mean()):+.1f}% [{100 * np.expm1(lo):.1f}, {100 * np.expm1(hi):.1f}], p = {p_of(x):.4f}')
