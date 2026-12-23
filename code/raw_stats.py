"""Group statistics for raw_check.py output. Usage: python raw_stats.py NPZ_DIR OUT_DIR

Two confirmatory questions, fixed before the data were seen (MATB-II, Holm over 2):
  1. does frontal theta still rise after uniform cleaning (log power)?
  2. does theta rise above the aperiodic (1/f) background?
All other rows are descriptive.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
L = ['Low', 'Medium', 'High']
BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 45))
FRONT, PAR = ['Fz', 'F3', 'F4', 'FCz'], ['Pz', 'P3', 'P4']


def aperiodic(f, p):
    """specparam fixed-mode fit, 2-40 Hz: offset, exponent, and log-power excess in theta and alpha."""
    from specparam import SpectralModel
    m = SpectralModel(peak_width_limits=(1.5, 10), max_n_peaks=6, min_peak_height=.05, aperiodic_mode='fixed', verbose=False)
    k = (f >= 2) & (f <= 40)
    m.fit(f[k], p[k], [2, 40])
    off, ex = m.get_params('aperiodic')
    y = np.log(p[k]) - np.log(10) * (off - ex * np.log10(f[k]))
    g = f[k]
    return off * np.log(10), ex, y[(g >= 4) & (g <= 8)].mean(), y[(g >= 8) & (g <= 13)].mean()


rows = []
for g in sorted(SRC.glob('sub-*.npz')):
    if '.tmp' in g.name:
        continue
    z = np.load(g)
    sub, ses, task = g.stem.split('_')
    if ses == 'S1' or ses == 'ses-S1':
        if sub in ('sub-25', 'sub-28'):  # identical recording in both folders, owner unknown
            continue
    f, ch = z['freqs'], list(z['ch'])
    for i, l in enumerate(['Medium'] if task == 'Flanker' else L):
        r = dict(subject=sub, session=ses, task=task, level=l, kept=z['kept'][i], seconds=z['seconds'][i], blink=z['blink'][i],
                 saccade=np.log(z['saccade'][i]), emg=np.log(z['emg'][i]), n_dropped=len(z['dropped']))
        for st in ('orig', 'pre', 'clean'):
            if f'psd_{st}' not in z:
                continue
            P = z[f'psd_{st}'][i]
            for rn, rc in (('frontal', FRONT), ('parietal', PAR)):
                p = P[[ch.index(c) for c in rc]].mean(0)
                for b, (lo, hi) in BANDS.items():
                    k = (f >= lo) & (f <= hi)
                    r[f'{st}_{rn}_{b}'] = np.log(np.trapezoid(p[k], f[k]))
                if st == 'clean':
                    for n, v in zip(('offset', 'exponent', 'theta_excess', 'alpha_excess'), aperiodic(f, p)):
                        r[f'{st}_{rn}_{n}'] = v
        r['clean_log_ab_ratio'] = r['clean_parietal_alpha'] - r['clean_frontal_beta']
        rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(OUT / 'raw_features.csv', index=False)
MEAS = [c for c in D.columns if c not in ('subject', 'session', 'task', 'level', 'n_dropped', 'seconds')]
print(D.groupby(['task', 'level']).size().unstack().to_string())


def table(d, c, t):
    return d[d.task == t].groupby(['subject', 'level'])[c].mean().unstack()[L].dropna()


def rm(P):
    Y = P.values
    n, k = Y.shape
    g = Y.mean()
    a = n * ((Y.mean(0) - g) ** 2).sum()
    e = ((Y - g) ** 2).sum() - a - k * ((Y.mean(1) - g) ** 2).sum()
    F = (a / (k - 1)) / (e / ((k - 1) * (n - 1)))
    H = np.eye(k) - 1 / k
    M = H @ np.cov(Y.T) @ H
    eps = np.trace(M) ** 2 / ((k - 1) * (M ** 2).sum())
    return F, stats.f.sf(F, (k - 1) * eps, (k - 1) * (n - 1) * eps), a / (a + e)


res = []
for t in ('MATB', 'N-Back'):
    for c in MEAS:
        P = table(D, c, t)
        F, p, eta = rm(P)
        x = (P.High - P.Low).values
        ci = stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x))
        res.append(dict(task=t, measure=c, n=len(P), low=P.Low.mean(), med=P.Medium.mean(), high=P.High.mean(), diff=x.mean(), lo=ci[0], hi=ci[1],
                        pct=100 * np.expm1(x.mean()), F=F, p_anova=p, eta2p=eta, p_high_low=stats.ttest_1samp(x, 0)[1], pos=int((x > 0).sum())))
R = pd.DataFrame(res)
notlog = R.measure.isin(['kept', 'blink', 'clean_frontal_exponent', 'clean_parietal_exponent'])
R.loc[notlog, 'pct'] = np.nan
R.to_csv(OUT / '6_raw_check.csv', index=False)
print(R.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
c = R[(R.task == 'MATB') & R.measure.isin(['clean_frontal_theta', 'clean_frontal_theta_excess'])]
p = c.p_anova.values
h = np.minimum(1, np.where(p == p.min(), 2 * p, np.maximum(p, 2 * p.min())))
print('\nCONFIRMATORY (MATB-II)\n', c.assign(p_holm=h)[['measure', 'pct', 'F', 'p_anova', 'p_holm', 'eta2p', 'pos']].to_string(index=False))

# Theta change with the change in eye movement and muscle proxies held at zero
rows = []
for t in ('MATB', 'N-Back'):
    dd = {c: (lambda P: (P.High - P.Low).values)(table(D, c, t)) for c in MEAS}
    for y in ('pre_frontal_theta', 'clean_frontal_theta', 'clean_frontal_theta_excess'):
        X = np.column_stack([np.ones(len(dd[y])), dd['blink'], dd['saccade'], dd['emg']])
        b, *_ = np.linalg.lstsq(X, dd[y], rcond=None)
        e = dd[y] - X @ b
        df = len(e) - X.shape[1]
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (e @ e) / df)
        rows.append(dict(task=t, outcome=y, adj_pct=100 * np.expm1(b[0]), p=2 * stats.t.sf(abs(b[0] / se[0]), df), r2=1 - e @ e / ((dd[y] - dd[y].mean()) ** 2).sum(),
                         **{f'r_{k}': stats.pearsonr(dd[y], dd[k])[0] for k in ('blink', 'saccade', 'emg')}))
A = pd.DataFrame(rows)
A.to_csv(OUT / '6b_raw_adjusted.csv', index=False)
print('\nADJUSTED FOR ARTEFACT PROXIES\n' + A.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
