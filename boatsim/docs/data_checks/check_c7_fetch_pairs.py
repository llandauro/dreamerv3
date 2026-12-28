"""C7: fetch consecutive boat-frame pairs for the footprint measurement.

Usage: python c7_fetch.py SESSION_NAME session_doi.csv OUT_DIR N_PAIRS
Picks pairs of consecutive frames (same video, index +1), both GPS fix 1 (PPK fixed), sigma < 3 cm,
|roll|,|pitch| < 5 deg, step 0.1-0.6 m, spread evenly over the session's depth quantiles, and
fetches only those members of PROCESSED_DATA_FRAMES.zip by byte range.
"""
import sys, os, io, json, time, struct, zlib, zipfile, urllib.request
import numpy as np, pandas as pd

UA = 'boatsim-data/0.1'; MIN_INTERVAL = 2.0; _last = [0.0]


def get(url, rng=None):
    for k in range(6):
        w = MIN_INTERVAL - (time.time() - _last[0])
        if w > 0: time.sleep(w)
        h = {'User-Agent': UA}
        if rng: h['Range'] = 'bytes=%d-%d' % rng
        try:
            _last[0] = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except Exception as e:
            print('  retry', k, e, flush=True); time.sleep(15 * 2 ** k)
    raise RuntimeError(url)


class HttpFile(io.RawIOBase):
    def __init__(s, url, size): s.url, s.size, s.pos = url, size, 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0): s.pos = {0: o, 1: s.pos + o, 2: s.size + o}[w]; return s.pos
    def read(s, n=-1):
        if n < 0: n = s.size - s.pos
        if n == 0: return b''
        d = get(s.url, (s.pos, s.pos + n - 1)); s.pos += len(d); return d


def member(url, i):
    """One request: local header + data (local extra field may differ from central one)."""
    blob = get(url, (i.header_offset, i.header_offset + 30 + len(i.filename) + 1024 + i.compress_size))
    n, e = struct.unpack('<HH', blob[26:30]); s = 30 + n + e
    data = blob[s:s + i.compress_size]
    return zlib.decompressobj(-15).decompress(data) if i.compress_type == 8 else data


def main(sess, index_csv, out, npairs):
    os.makedirs(out, exist_ok=True)
    idx = pd.read_csv(index_csv).set_index('session_name')
    rid = idx.loc[sess, 'session_doi'].rsplit('.', 1)[1]
    recf = f'{out}/record.json'
    if not os.path.exists(recf):
        open(recf, 'wb').write(get(f'https://zenodo.org/api/records/{rid}'))
    rec = json.load(open(recf)); vf = f'{out}/versions.json'
    if not os.path.exists(vf):
        open(vf, 'wb').write(get(f"https://zenodo.org/api/records/{rec['id']}/versions?size=25&allversions=true"))
    files = {}
    for h in sorted(json.load(open(vf))['hits']['hits'], key=lambda h: h['created']):
        files.update({f['key']: f for f in h['files']})   # newest version holding each file wins
    mf = f'{out}/METADATA.zip'
    if not os.path.exists(mf):
        open(mf, 'wb').write(get(files['METADATA.zip']['links']['self']))
    m = pd.read_csv(zipfile.ZipFile(mf).open('metadata.csv'))
    ex = m.FileName.str.extract(r'_(\d+)_(\d+)\.jpe?g$').astype(float)
    m['vid'], m['idx'] = ex[0], ex[1]
    m = m.sort_values(['vid', 'idx']).reset_index(drop=True)
    lat0 = np.deg2rad(m.GPSLatitude.mean()); R = 6371000
    m['x'] = np.deg2rad(m.GPSLongitude) * R * np.cos(lat0); m['y'] = np.deg2rad(m.GPSLatitude) * R
    a, b = m.iloc[:-1].reset_index(drop=True), m.iloc[1:].reset_index(drop=True)
    step = np.hypot(b.x - a.x, b.y - a.y)
    ok = ((b.vid == a.vid) & (b.idx == a.idx + 1) & (a.GPSfix == 1) & (b.GPSfix == 1)
          & (np.maximum(a.GPSsde, a.GPSsdn) < 0.03) & (np.maximum(b.GPSsde, b.GPSsdn) < 0.03)
          & (a.GPSRoll.abs() < 5) & (a.GPSPitch.abs() < 5) & (b.GPSRoll.abs() < 5) & (b.GPSPitch.abs() < 5)
          & (step > 0.1) & (step < 0.6) & a.GPSAltitude.notna())
    cand = pd.DataFrame(dict(f1=a.FileName, f2=b.FileName, step=step, depth=-(a.GPSAltitude + b.GPSAltitude) / 2,
                             track=a.GPSTrack, track2=b.GPSTrack, dx=b.x - a.x, dy=b.y - a.y))[ok]
    cand = cand[cand.depth > 0.3].sort_values('depth').reset_index(drop=True)
    print(sess, 'candidate pairs', len(cand), 'depth', cand.depth.quantile([0, .5, 1]).round(2).tolist(), flush=True)
    pick = cand.iloc[np.unique(np.linspace(0, len(cand) - 1, npairs).round().astype(int))]
    pick.to_csv(f'{out}/pairs.csv', index=False)
    fz = files['PROCESSED_DATA_FRAMES.zip']; url = fz['links']['self']
    z = zipfile.ZipFile(HttpFile(url, fz['size']))
    by = {os.path.basename(i.filename): i for i in z.infolist()}
    for k, r in pick.iterrows():
        for f in (r.f1, r.f2):
            p = f'{out}/{f}'
            if not os.path.exists(p):
                open(p, 'wb').write(member(url, by[f]))
        print(' pair', k, round(r.depth, 2), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
