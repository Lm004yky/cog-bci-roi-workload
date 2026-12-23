"""Download only the MATB-II, N-Back and Flanker recordings (and behaviour) of the 28 distinct participants from Zenodo 7413650.
Usage: python download_raw.py DEST   (needs remotezip, requests)
Resumes inside a file after a dropped connection or a restart; size and CRC-32 are checked before a file is kept."""
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from remotezip import RemoteZip

DEST = Path(sys.argv[1])
SUBJECTS = [f'sub-{i:02d}' for i in (*range(1, 27), 28, 29)]  # sub-27 is a copy of sub-17
GROUPS = [('MATBeasy', 'MATBmed', 'MATBdiff'), ('zeroBACK', 'oneBACK', 'twoBACK'), ('Flanker',)]
LIMIT = time.time() + 24 * 3600


def log(*a):
    print(time.strftime('%d %H:%M:%S'), *a, flush=True)


def keep_trying(what, fn):
    wait = 5
    while time.time() < LIMIT:
        try:
            return fn()
        except Exception as e:
            log('retry', what, type(e).__name__, str(e)[:80])
            time.sleep(wait)
            wait = min(60, wait * 2)
    raise TimeoutError(what)


def fetch(url, i, f):
    """Raw compressed bytes go to a .z file that is appended to on every resume, then decompressed and checked."""
    z = f.with_name(f.name + '.z')

    def rng(a, b):
        r = requests.get(url, headers={'Range': f'bytes={a}-{b}'}, stream=True, timeout=(20, 45))
        r.raise_for_status()
        if r.status_code != 206:
            raise OSError('server ignored the range request')
        return r

    def step():
        h = rng(i.header_offset, i.header_offset + 29).content
        if h[:4] != b'PK\x03\x04':
            raise OSError('bad local header')
        start = i.header_offset + 30 + int.from_bytes(h[26:28], 'little') + int.from_bytes(h[28:30], 'little')
        have = z.stat().st_size if z.exists() else 0
        if have < i.compress_size:
            with rng(start + have, start + i.compress_size - 1) as r, open(z, 'ab') as o:
                for c in r.iter_content(1 << 18):
                    o.write(c)
        if z.stat().st_size < i.compress_size:
            raise OSError('incomplete')
        data = z.read_bytes()
        try:
            data = zlib.decompress(data, -15) if i.compress_type == 8 else data
            ok = len(data) == i.file_size and zlib.crc32(data) == i.CRC
        except zlib.error:
            ok = False
        if not ok:
            z.unlink()
            raise OSError('checksum mismatch, starting this file again')
        part = f.with_name(f.name + '.part')
        part.write_bytes(data)
        part.replace(f)
        z.unlink()

    keep_trying(f'{f.relative_to(DEST)}', step)


def get(job):
    names, sub = job
    url = f'https://zenodo.org/api/records/7413650/files/{sub}.zip/content'

    def listing():
        with RemoteZip(url, timeout=45) as z:
            return z.infolist()

    for i in keep_trying(f'{sub} listing', listing):
        p = i.filename.split('/')
        eeg = p[-1].split('.')[0] in names and p[-1].endswith(('.set', '.fdt'))
        beh = names == GROUPS[0] and len(p) > 1 and p[-2] == 'behavioral' and p[-1].endswith('.mat')
        if not (eeg or beh) or '..' in p or p[0] != sub or (sub == 'sub-28' and 'ses-S1' in p):  # its S1 is a copy of sub-25 S1
            continue
        f = DEST.joinpath(*p)
        if f.exists() and f.stat().st_size == i.file_size:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        fetch(url, i, f)
    log('done', sub, names[0])


with ThreadPoolExecutor(5) as ex:
    list(ex.map(get, [(g, s) for g in GROUPS for s in SUBJECTS]))
log('ALL DONE')
