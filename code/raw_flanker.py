"""Does adding Flanker (Medium only) change the alpha/beta workload result on the re-cleaned recordings?
Usage: python raw_flanker.py RESULTS_DIR   (needs raw_features.csv that includes Flanker)

Fixed before any Flanker recording was processed:
- Confirmatory (Holm over 2: log and raw scale): Medium alpha/beta with Flanker minus Medium without it, paired t-test.
- The confound counts as replicated on the re-cleaned data only if this shift is significant on both scales.
- Descriptive: workload ANOVA with Flanker, without it and task-balanced; the inverted-U contrast
  Medium - mean(Low, High); Flanker against each Medium task. The same for 'orig' and 'pre' spectra.
Tasks are pooled by amount of kept recording, as pooling of epochs did in the submitted analysis.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from raw_ratio_stats import rm

OUT = Path(sys.argv[1])
D = pd.read_csv(OUT / 'raw_features.csv')
L = ['Low', 'Medium', 'High']
D['w'] = D.kept * D.seconds
rows = []


def pool(d, c):
    x = d.assign(v=d[c] * d.w).groupby(['subject', 'level'])[['v', 'w']].sum()
    return (x.v / x.w).unstack()[L]


def paired(x):
    ci = stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x))
    t, p = stats.ttest_1samp(x, 0)
    return dict(diff=x.mean(), lo=ci[0], hi=ci[1], stat=t, p=p, pos=int((x > 0).sum()))


for s in ('clean', 'pre', 'orig'):
    for scale in ('log', 'raw'):
        v = D[f'{s}_parietal_alpha'] - D[f'{s}_frontal_beta']
        D['r'] = v if scale == 'log' else np.exp(v)
        nf = D[D.task != 'Flanker']
        cell = nf.groupby(['subject', 'task', 'level']).r.mean().unstack()[L]
        fl = D[D.task == 'Flanker'].groupby('subject').r.mean()
        V = {'with Flanker': pool(D, 'r'), 'without Flanker': pool(nf, 'r'), 'task-balanced': cell.groupby('subject').mean()}
        base = dict(spectra=s, scale=scale)
        rows.append(dict(**base, test='CONFIRMATORY Medium with - without Flanker' if s == 'clean' else 'Medium with - without Flanker',
                         n=len(fl), **paired(V['with Flanker'].Medium - V['without Flanker'].Medium)))
        for n, P in V.items():
            F, p = rm(P.values)
            rows.append(dict(**base, test=f'workload ANOVA, {n}', n=len(P), **P.mean().to_dict(), stat=F, p=p))
            rows.append(dict(**base, test=f'Medium - mean(Low, High), {n}', n=len(P), **paired(P.Medium - (P.Low + P.High) / 2)))
        for t in ('MATB', 'N-Back'):
            rows.append(dict(**base, test=f'Flanker - {t} Medium', n=len(fl), **paired(fl - cell.xs(t, level='task').Medium)))
R = pd.DataFrame(rows)
k = R.test.str.startswith('CONFIRMATORY')
p = R.loc[k, 'p'].values
R.loc[k, 'p_holm'] = np.minimum(1, np.where(p == p.min(), 2 * p, np.maximum(p, 2 * p.min())))
R.to_csv(OUT / '7_raw_flanker.csv', index=False)
print(R.to_string(index=False, float_format=lambda x: f'{x:.3g}', na_rep=''))
