"""Alpha/beta and theta across both tasks from raw_features.csv (descriptive). Usage: python raw_ratio.py RESULTS_DIR"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
OUT = Path(sys.argv[1])
D = pd.read_csv(OUT / 'raw_features.csv')
L = ['Low', 'Medium', 'High']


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


cols = ['clean_frontal_theta', 'clean_frontal_theta_excess', 'clean_frontal_alpha_excess', 'clean_parietal_alpha_excess']
for s in ('orig', 'pre', 'clean'):
    D[f'{s}_ratio_log'] = D[f'{s}_parietal_alpha'] - D[f'{s}_frontal_beta']
    D[f'{s}_ratio_raw'] = np.exp(D[f'{s}_ratio_log'])
    cols += [f'{s}_ratio_log', f'{s}_ratio_raw']
rows = []
for c in cols:
    P = D.groupby(['subject', 'task', 'level'])[c].mean().unstack()[L]
    m, n = P.xs('MATB', level='task').values, P.xs('N-Back', level='task').values
    for t, Y in (('both tasks, equal weight', (m + n) / 2), ('MATB', m), ('N-Back', n), ('task x workload', m - n)):
        F, p = rm(Y)
        rows.append(dict(measure=c, test=t, low=Y[:, 0].mean(), medium=Y[:, 1].mean(), high=Y[:, 2].mean(), F=F, p=p))
R = pd.DataFrame(rows)
R.to_csv(OUT / '6c_raw_by_task.csv', index=False)
print(R.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
