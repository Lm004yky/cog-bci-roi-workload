"""Find duplicated recordings and changed electrode labels in COG-BCI versions 1 and 4 on Zenodo.
Usage: python check_versions.py     (reads only archive listings and a few small header files)"""
import io
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import scipy.io
from remotezip import RemoteZip

VERSIONS = {'version 1': 6874129, 'version 4': 7413650}
LABEL_CHECK = (1, 5, 12, 16, 25, 29)


def retry(fn, *a):
    for k in range(8):
        try:
            return fn(*a)
        except Exception:
            if k == 7:
                raise


def archive(record, s):
    return RemoteZip(f'https://zenodo.org/api/records/{record}/files/sub-{s:02d}.zip/content', timeout=45)


def signals(record, s):
    """(CRC-32, size) of every EEG signal file, keyed by session/file."""
    with archive(record, s) as z:
        return {i.filename.split('ses-')[1].split('/')[0] + '/' + i.filename.split('/')[-1]: (i.CRC, i.file_size)
                for i in z.infolist() if i.filename.endswith('.fdt')}


def labels(record, s):
    with archive(record, s) as z:
        name = next(i.filename for i in z.infolist() if i.filename.endswith('ses-S1/eeg/MATBeasy.set'))
        m = scipy.io.loadmat(io.BytesIO(z.read(name)), squeeze_me=True, struct_as_record=False)
    return [str(c.labels) for c in (m['EEG'].chanlocs if 'EEG' in m else m['chanlocs'])]


with ThreadPoolExecutor(6) as ex:
    for v, r in VERSIONS.items():
        files = dict(zip(range(1, 30), ex.map(lambda s: retry(signals, r, s), range(1, 30))))
        owners = defaultdict(set)
        for s, fs in files.items():
            for name, c in fs.items():
                owners[c].add((s, name.split('/')[0]))
        shared = Counter(tuple(sorted({s for s, _ in o})) for o in owners.values() if len({s for s, _ in o}) > 1)
        print(f'\n{v}: signal files shared between participants')
        for who, n in shared.items():
            ses = sorted({x for o in owners.values() if tuple(sorted({s for s, _ in o})) == who for _, x in o})
            print('  participants', ', '.join(map(str, who)), f'- {n} files, sessions {", ".join(ses)}')
    jobs = [(r, s) for s in LABEL_CHECK for r in VERSIONS.values()]
    lab = dict(zip(jobs, ex.map(lambda j: retry(labels, *j), jobs)))
print('\nElectrode labels that differ between versions 1 and 4')
for s in LABEL_CHECK:
    a, b = (lab[r, s] for r in VERSIONS.values())
    print(f'  participant {s}: {sum(x != y for x, y in zip(a, b))} of {len(b)}')
