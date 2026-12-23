"""Eligible boat-drone pairs: for every drone flight with an orthophoto outline, the boat frames
(any site name) that lie inside the orthophoto and were taken within N days of the flight.

Usage:
  python check_pairs.py OUT.csv metadata_images.parquet metadata_multilabel_predictions.parquet C5_DIR [C5_DIR ...]
Each C5_DIR holds c5_results.json and head/<flight>_alpha.npy from check_c5_orthophotos.py.

Same rules as check_c5_coverage.py: boat frames with GPS fix 1, not predicted Useless/Blurred;
labelled = within 1.5 m (value.max_gap_m) of such a frame, on a 0.5 m grid; a window counts if it
is >= 80 % labelled and inside the orthophoto (non-overlapping grid squares of 20 m and 40 m).
Frames without model predictions are dropped (they carry no label).
Live coral = any Acropora / non-Acropora growth form (not Coral_free) or Living_coral predicted 1.
Matching is spatial, not by site name: at Aldabra the drone and boat sessions use different names.
"""
import sys, json, datetime as dt, numpy as np, pandas as pd, pyarrow.parquet as pq
from rasterio.warp import transform as rtransform
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt

OUT, IMG, PRED, C5S = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
CELL, GAP, LIMITS = 0.5, 1.5, [30, 60, 90, 100000]   # 100000 = any date
day = lambda s: dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))

d = pq.read_table(IMG, columns=['relative_file_path', 'FileName', 'GPSLatitude', 'GPSLongitude', 'GPSFix']).to_pandas()
d['sess'] = d.relative_file_path.fillna('').str.split('/').str[0]
d = d[d.sess.str.contains('_ASV-') & (d.GPSFix == 1)].dropna(subset=['GPSLatitude'])
p = pq.read_table(PRED).to_pandas()
coral = [c for c in p.columns if c.startswith('Acropora') or c == 'Living_coral'
         or (c.startswith('Non-acropora') and c != 'Non-acropora_Coral_free')]
p['coral'] = p[coral].max(axis=1) > 0
p['bad'] = p[['Useless', 'Blurred']].max(axis=1) > 0
d = d.merge(p[['FileName', 'coral', 'bad']], on='FileName', how='left')
d = d[d.bad == False].drop(columns='bad')
d['date'] = d.sess.str[:8].map(day)
d['boat_site'] = d.sess.str.split('_').str[1].str.upper()
print('usable boat frames', len(d), flush=True)

res = {}
for c5 in C5S:
    for k, v in json.load(open(f'{c5}/c5_results.json')).items():
        v['dir'] = c5; res[k] = v
xy = {}   # boat frame coordinates per CRS
rows = []
for name, r in sorted(res.items()):
    o = r.get('ortho')
    if not o or 'outline' not in o:
        rows.append(dict(flight=name, drone_site=r['site'].upper(), date=str(day(name)), has_ortho=bool(o)))
        continue
    crs = o['crs']
    if crs not in xy:
        xy[crs] = rtransform('EPSG:4326', crs, d.GPSLongitude.values, d.GPSLatitude.values)
    X, Y = np.asarray(xy[crs][0]), np.asarray(xy[crs][1])
    A = np.load(f"{r['dir']}/head/{name}_alpha.npy") > 0
    T = Affine(*o['outline']['transform']); Ti = ~T
    c, rr = Ti * (X, Y)
    ok = (rr >= 0) & (rr < A.shape[0]) & (c >= 0) & (c < A.shape[1])
    ins = np.zeros(len(d), bool); ins[ok] = A[rr[ok].astype(int), c[ok].astype(int)]
    g = d[ins].assign(x=X[ins], y=Y[ins])
    gap = (g.date - day(name)).map(lambda t: abs(t.days)) if len(g) else pd.Series(dtype=int)
    row = dict(flight=name, drone_site=r['site'].upper(), date=str(day(name)), has_ortho=True,
               crs=crs, cm_px=round(o['res'][0] * 100, 2), ortho_ha=round(A.sum() * abs(T.a * T.e) / 1e4, 1),
               boat_sites=' '.join(sorted(g.boat_site.unique())) if len(g) else '',
               nearest_boat_days=int(gap.min()) if len(g) else None)
    for L in LIMITS:
        tag = 'any' if L == 100000 else f'{L}d'
        h = g[gap <= L] if len(g) else g
        row[f'sessions_{tag}'] = h.sess.nunique() if len(h) else 0
        row[f'frames_{tag}'] = len(h)
        row[f'coral_{tag}'] = round(h.coral.mean(), 2) if len(h) else None
        if len(h):
            x0, y1 = h.x.min() - 50, h.y.max() + 50
            nx, ny = int((h.x.max() + 50 - x0) / CELL) + 1, int((y1 - (h.y.min() - 50)) / CELL) + 1
            occ = np.ones((ny, nx), bool)
            occ[((y1 - h.y) / CELL).astype(int), ((h.x - x0) / CELL).astype(int)] = False
            lab = distance_transform_edt(occ) * CELL <= GAP
            jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
            ac, ar = Ti * ((x0 + (jj + .5) * CELL).ravel(), (y1 - (ii + .5) * CELL).ravel())
            m = np.zeros(ac.shape, bool); k2 = (ar >= 0) & (ar < A.shape[0]) & (ac >= 0) & (ac < A.shape[1])
            m[k2] = A[ar[k2].astype(int), ac[k2].astype(int)]
            both = lab & m.reshape(lab.shape)
            row[f'labelled_ha_{tag}'] = round(both.sum() * CELL ** 2 / 1e4, 2)
            for wm in (20, 40):
                k = int(wm / CELL); H, W = (ny // k) * k, (nx // k) * k
                f = both[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
                row[f'w{wm}_{tag}'] = int((f >= .8).sum())
        else:
            row[f'labelled_ha_{tag}'] = 0.0; row[f'w20_{tag}'] = 0; row[f'w40_{tag}'] = 0
    rows.append(row)
    print(name, row.get('boat_sites'), row.get('w40_30d'), row.get('w20_30d'), flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
print('wrote', OUT, len(rows))
