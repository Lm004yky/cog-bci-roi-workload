"""Artefact check of the theta effect on the raw recordings: one ICA per participant x session x task.

Usage: python raw_check.py RAW_DIR OUT_DIR [N_WORKERS]     (resumable; skips incomplete downloads)

Plan fixed before looking at any condition difference:
- 250 Hz, 50/100 Hz notch, 1-100 Hz, bad channels interpolated, average reference.
- The three levels of a task are cleaned together, so cleaning cannot differ by level.
- ICLabel: drop eye, muscle, heart, line and channel-noise components with probability >= .70.
- 2-s windows (50% overlap); windows where any ROI channel exceeds 150 uV peak-to-peak are dropped.
- Saved per file: spectra as recorded ('orig'), after average reference ('pre'), after ICA + rejection ('clean'),
  and artefact proxies.
"""
import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '2')
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
TASKS = {'MATB': ['MATBeasy', 'MATBmed', 'MATBdiff'], 'N-Back': ['zeroBACK', 'oneBACK', 'twoBACK'],
         'Flanker': ['Flanker']}  # Flanker has one level only (labelled Medium)
ROI = ['Fz', 'F3', 'F4', 'FCz', 'Pz', 'P3', 'P4']
FS = 250


def spectra(x, keep=None):
    """Channel x frequency PSD (uV^2/Hz), mean over 2-s Hann windows; also returns the windows."""
    from scipy.signal import get_window
    n = 2 * FS
    w = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)[:, ::n // 2]
    if keep is not None:
        w = w[:, keep]
    h = get_window('hann', n)
    p = np.zeros((x.shape[0], n // 2 + 1))
    for i in range(w.shape[1]):
        y = w[:, i] - w[:, i].mean(1, keepdims=True)
        p += np.abs(np.fft.rfft(y * h)) ** 2
    p *= 2 / (FS * (h ** 2).sum() * max(1, w.shape[1]))
    return p


def ptp(x):
    n = 2 * FS
    w = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)[:, ::n // 2]
    return np.stack([w[:, i].max(1) - w[:, i].min(1) for i in range(w.shape[1])], 1)


def run(job):
    sub, ses, task, d = job
    target = OUT / f'{sub}_{ses}_{task}.npz'
    if target.exists():
        return f'{target.stem} cached'
    import mne
    from mne.preprocessing import ICA
    from mne_icalabel import label_components
    from scipy.signal import find_peaks
    warnings.filterwarnings('ignore')
    mne.set_log_level('ERROR')
    raws = []
    for f in TASKS[task]:
        r = mne.io.read_raw_eeglab(d / f'{f}.set', preload=True)
        r.set_annotations(None)
        r.pick('eeg')
        r.notch_filter([50, 100]).filter(1, 100).resample(FS)
        raws.append(r)
    n = [r.n_times for r in raws]
    raw = mne.concatenate_raws(raws)
    raw.set_annotations(None)
    x = raw.get_data()
    orig = x * 1e6  # as recorded: reference on the forehead, no re-referencing, no ICA
    # The recording reference sits next to Fp/AF, which makes them look small and unrelated to the rest,
    # so bad channels are judged after a robust (median) re-reference.
    x = x - np.median(x, 0)
    s = np.log(np.median(np.abs(x), 1) + 1e-12)
    z = (s - np.median(s)) / (1.4826 * np.median(np.abs(s - np.median(s))))
    # Blinks make Fp/AF channels large without making them bad, so amplitude only counts elsewhere;
    # any channel is bad if it is flat or unrelated to every other channel.
    r = np.abs(np.corrcoef(x[:, ::5]))
    np.fill_diagonal(r, 0)
    best = np.sort(r, 1)[:, -4:].mean(1)
    bads = [c for c, v, q in zip(raw.ch_names, z, best)
            if v < -5 or q < .4 or (v > 5 and not c.startswith(('Fp', 'AF')))]
    raw.info['bads'] = list(bads)
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference('average')
    pre = raw.get_data() * 1e6
    ica = ICA(n_components=min(40, len(raw.ch_names) - 1 - len(bads)), method='picard', random_state=42,
              max_iter=500, fit_params=dict(ortho=False, extended=True))
    ica.fit(raw, decim=2, reject=dict(eeg=1500e-6))
    lab = label_components(raw, ica, method='iclabel')
    drop = [i for i, (l, p) in enumerate(zip(lab['labels'], lab['y_pred_proba'])) if l not in ('brain', 'other') and p >= .7]
    ica.exclude = drop
    clean = ica.apply(raw.copy()).get_data() * 1e6
    ch = raw.ch_names
    ix = [ch.index(c) for c in ROI]
    res = dict(ch=np.array(ch), freqs=np.fft.rfftfreq(2 * FS, 1 / FS), files=np.array(TASKS[task]), bads=np.array(bads, dtype=str),
               dropped=np.array([lab['labels'][i] for i in drop], dtype=str))
    edges = np.cumsum([0] + n)
    G, P, C, kept, sec, blink, saccade, emg = [], [], [], [], [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        p, c = pre[:, a:b], clean[:, a:b]
        G.append(spectra(orig[:, a:b]))
        keep = (ptp(c[ix]) < 150).all(0)
        pp = spectra(p)
        P.append(pp)
        C.append(spectra(c, keep))
        kept.append(keep.mean())
        sec.append((b - a) / FS)
        # blinks: peaks > 75 uV above the median at Fp1/Fp2; horizontal eye movement: F7-F8 variability, 1-8 Hz
        v = mne.filter.filter_data(p[[ch.index('Fp1'), ch.index('Fp2')]].mean(0), FS, 1, 10)
        blink.append(len(find_peaks(v - np.median(v), height=75, distance=int(.25 * FS))[0]) / ((b - a) / FS / 60))
        hz = mne.filter.filter_data(p[ch.index('F7')] - p[ch.index('F8')], FS, 1, 8)
        saccade.append(np.median(np.abs(hz)))
        f = res['freqs']
        t = [ch.index(k) for k in ('T7', 'T8', 'FT7', 'FT8', 'FT9', 'FT10', 'TP7', 'TP8')]
        emg.append(np.exp(np.log(pp[t][:, (f >= 55) & (f <= 95)].mean(1)).mean()))
    np.savez_compressed(target.with_suffix('.tmp.npz'), psd_orig=G, psd_pre=P, psd_clean=C, kept=kept, seconds=sec, blink=blink, saccade=saccade, emg=emg, **res)
    target.with_suffix('.tmp.npz').replace(target)
    return f'{target.stem} bad={bads} dropped={len(drop)}/{ica.n_components_} kept={np.round(kept, 2)}'


def safe(job):
    try:
        return run(job)
    except Exception as e:
        return f'ERROR {job[:3]} {type(e).__name__}: {e}'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for d in sorted(RAW.glob('sub-*/**/ses-S*/eeg')):
        sub = d.relative_to(RAW).parts[0]
        for t, fs in TASKS.items():
            if all((d / f'{f}{e}').exists() for f in fs for e in ('.set', '.fdt')):
                jobs.append((sub, d.parent.name, t, d))
    if len(sys.argv) > 4:
        jobs = jobs[:int(sys.argv[4])]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        for m in ex.map(safe, jobs):
            print(m, flush=True)
