"""Paper figures and supplementary tables from raw_features.csv (28 participants).
Usage: python figures_n28.py RESULTS_DIR FIG_DIR TABLE_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RES, FIG, TAB = map(Path, sys.argv[1:4])
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
D = pd.read_csv(RES / 'raw_features.csv')
L = ['Low', 'Medium', 'High']
D['w'] = D.kept * D.seconds
D['r'] = D.clean_parietal_alpha - D.clean_frontal_beta
BLUE, ORANGE, AQUA, INK, MUTED = '#257de0', '#f47230', '#00a383', '#191919', '#666666'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.axisbelow': True, 'pdf.fonttype': 42, 'savefig.dpi': 300})


def ci(P):
    """95% within-participant CI half-widths (Cousineau-Morey)."""
    Y = P.values
    n, k = Y.shape
    Z = Y - Y.mean(1, keepdims=True) + Y.mean()
    return stats.t.ppf(.975, n - 1) * Z.std(0, ddof=1) / np.sqrt(n) * np.sqrt(k / (k - 1))


def pool(d):
    x = d.assign(v=d.r * d.w).groupby(['subject', 'level'])[['v', 'w']].sum()
    return (x.v / x.w).unstack()[L]


def by_level(c, t):
    return D[D.task == t].groupby(['subject', 'level'])[c].mean().unstack()[L]


def finish(f, name):
    f.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    f.savefig(FIG / f'{name}.png', bbox_inches='tight')


# Figure 1: task composition
f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, constrained_layout=True)
for lab, P, col, m, dx in (('Flanker included', pool(D), ORANGE, 'o', -.04), ('Flanker excluded', pool(D[D.task != 'Flanker']), BLUE, 's', .04)):
    ax[0].errorbar(np.arange(3) + dx, P.mean(), ci(P), color=col, marker=m, ms=6, lw=2, elinewidth=1.2, label=lab)
ax[0].set_xticks(range(3), L)
ax[0].set_xlim(-.3, 2.3)
ax[0].set_xlabel('Workload label')
ax[0].set_ylabel('Alpha/beta ratio (log)')
ax[0].legend(frameon=False, loc='lower left', fontsize=8)
ax[0].set_title('a  Tasks pooled by label', loc='left', fontsize=9, fontweight='bold')
P = D.assign(cell=D.task + D.level).groupby(['subject', 'cell']).r.mean().unstack()
P = P[[t + l for t in ('N-Back', 'MATB') for l in L] + ['FlankerMedium']]
h = ci(P)
xs = [0, 1, 2, 3.6, 4.6, 5.6, 7.2]
for ix, col, m, n in (([0, 1, 2], BLUE, 's', 'N-Back'), ([3, 4, 5], AQUA, '^', 'MATB-II'), ([6], ORANGE, 'o', 'Flanker')):
    X = [xs[i] for i in ix]
    ax[1].errorbar(X, P.mean().iloc[ix], h[ix], color=col, marker=m, ms=6, lw=2, elinewidth=1.2)
    ax[1].text(np.mean(X), .97, n, ha='center', fontsize=8.5)
ax[1].set_xticks(xs, ['Low', 'Med', 'High', 'Low', 'Med', 'High', 'Med'])
ax[1].set_xlabel('Workload label within task')
ax[1].set_ylim(-.25, 1.05)
ax[1].set_title('b  Each task separately', loc='left', fontsize=9, fontweight='bold')
for a in ax:
    a.grid(axis='y', color='#eeeeee', lw=.8)
finish(f, 'Fig1')

# Figure 2: broadband change, and theta above the aperiodic background
f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
B = ['delta', 'theta', 'alpha', 'beta', 'gamma']
y = np.arange(5)[::-1]
for t, n, col, m, dy in (('N-Back', 'N-Back', BLUE, 's', .15), ('MATB', 'MATB-II', AQUA, '^', -.15)):
    X = np.array([(lambda q: (q.High - q.Low).values)(by_level(f'clean_frontal_{b}', t)) for b in B])
    e = stats.t.ppf(.975, X.shape[1] - 1) * stats.sem(X, axis=1)
    c, lo, hi = (100 * np.expm1(v) for v in (X.mean(1), X.mean(1) - e, X.mean(1) + e))
    ax[0].errorbar(c, y + dy, xerr=[c - lo, hi - c], color=col, marker=m, ms=6, ls='', elinewidth=1.4, label=n)
    P = by_level('clean_frontal_theta_excess', t)
    ax[1].errorbar(np.arange(3) + dy / 4, P.mean(), ci(P), color=col, marker=m, ms=6, lw=2, elinewidth=1.2, label=n)
ax[0].axvline(0, color=MUTED, lw=1)
ax[0].set_yticks(y, [b.capitalize() for b in B])
ax[0].set_xlabel('Change in frontal power, High vs Low (%)')
ax[0].grid(axis='x', color='#eeeeee', lw=.8)
ax[0].set_title('a  Total power in each band', loc='left', fontsize=9, fontweight='bold')
ax[0].legend(frameon=False, loc='center right', fontsize=8)
ax[1].set_xticks(range(3), L)
ax[1].set_xlim(-.3, 2.3)
ax[1].set_xlabel('Workload level')
ax[1].set_ylabel('Theta above 1/f background (log)')
ax[1].legend(frameon=False, loc='lower right', fontsize=8)
ax[1].grid(axis='y', color='#eeeeee', lw=.8)
ax[1].set_title('b  Theta above the 1/f background', loc='left', fontsize=9, fontweight='bold')
finish(f, 'Fig2')

# Supplementary tables
pf = lambda p: '$<$.001' if p < .001 else f'{p:.3f}'.lstrip('0')
num = lambda v, d=3: f'{v:.{d}f}'.replace('-', '$-$')
R = pd.read_csv(RES / '6_raw_check.csv')
names = {**{f'clean_{r}_{b}': f'{r.capitalize()} {b}, total' for r in ('frontal', 'parietal') for b in B},
         'clean_frontal_theta_excess': 'Frontal theta above 1/f', 'clean_parietal_theta_excess': 'Parietal theta above 1/f',
         'clean_frontal_alpha_excess': 'Frontal alpha above 1/f', 'clean_parietal_alpha_excess': 'Parietal alpha above 1/f',
         'clean_frontal_exponent': 'Frontal 1/f exponent', 'clean_parietal_exponent': 'Parietal 1/f exponent',
         'clean_log_ab_ratio': 'Alpha/beta ratio', 'pre_frontal_theta': 'Frontal theta, before ICA', 'orig_frontal_theta': 'Frontal theta, as recorded',
         'blink': 'Blinks per minute', 'saccade': 'Horizontal eye-movement index', 'emg': 'Muscle index (55--95 Hz)'}
out = []
for t, n in (('MATB', 'MATB-II'), ('N-Back', 'N-Back')):
    out.append(rf'\multicolumn{{8}}{{l}}{{\textit{{{n}}}}}\\')
    q = R[R.task == t].set_index('measure')
    for k, v in names.items():
        r = q.loc[k]
        out.append(' & '.join([v, *(num(r[c]) for c in ('low', 'med', 'high')), f"{num(r['diff'])} [{num(r.lo)}, {num(r.hi)}]", num(r.F, 2), pf(r.p_anova), num(r.eta2p, 2)]) + r'\\')
(TAB / 'S1.tex').write_text('\n'.join(out))
F = pd.read_csv(RES / '7_raw_flanker.csv')
out = []
for s, n in (('clean', 'After ICA (main analysis)'), ('pre', 'Average reference, before ICA'), ('orig', 'As recorded')):
    out.append(rf'\multicolumn{{5}}{{l}}{{\textit{{{n}}}}}\\')
    for _, r in F[F.spectra == s].iterrows():
        a = 'ANOVA' in r.test
        test = r.test.replace('CONFIRMATORY ', '').replace(' - ', ' $-$ ').replace('MATB', 'MATB-II')
        test = test.replace('with $-$ without Flanker', 'with $-$ without Flanker')
        est = ' / '.join(num(r[l], 2) for l in L) if a else f"{num(r['diff'])} [{num(r.lo)}, {num(r.hi)}]"
        out.append(' & '.join([test[0].upper() + test[1:], r.scale, est, ('$F$ = ' if a else '$t$ = ') + num(r.stat, 2), pf(r.p)]) + r'\\')
(TAB / 'S2.tex').write_text('\n'.join(out))
print(pool(D).mean().round(3).to_dict(), pool(D[D.task != 'Flanker']).mean().round(3).to_dict())
M = D[D.level == 'Medium'].groupby(['subject', 'task']).w.sum().unstack()
print('Flanker share of Medium time', (M.Flanker / M.sum(axis=1)).mean().round(3))
