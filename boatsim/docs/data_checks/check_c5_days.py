"""C5 with labels.max_days_from_flight: windows per drone flight using only boat sessions within MAXD days of the flight.

Usage: python check_c5_days.py C5_DIR metadata_images.parquet metadata_multilabel_predictions.parquet MAXD
C5_DIR holds c5_results.json and head/<flight>_alpha.npy from check_c5_orthophotos.py. Same rules as
check_c5_coverage.py (GPS fix 1, not Useless/Blurred, labelled = within 1.5 m, windows >= 80 % labelled).
Result for 30 days (all six sites): c5_flights_30d.csv
"""
import sys, json, datetime as dt, numpy as np, pandas as pd, pyarrow.parquet as pq
from rasterio.warp import transform as rtransform
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt
C5, IMG, PRED, MAXD = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
CELL, GAP = 0.5, 1.5
res = json.load(open(f'{C5}/c5_results.json'))
d = pq.read_table(IMG, columns=['relative_file_path','FileName','GPSLatitude','GPSLongitude','GPSFix']).to_pandas()
d['sess'] = d.relative_file_path.fillna('').str.split('/').str[0]
d = d[d.sess.str.contains('_ASV-') & (d.GPSFix == 1)].dropna(subset=['GPSLatitude'])
d['site'] = d.sess.str.split('_').str[1]
p = pq.read_table(PRED).to_pandas()
cols = [c for c in p.columns if c in ('Useless','Blurred')]
key = 'FileName' if 'FileName' in p.columns else p.columns[0]
d = d[~d.FileName.isin(set(p.loc[p[cols].max(axis=1) > 0, key]))]
d['x'], d['y'] = rtransform('EPSG:4326','EPSG:32740', d.GPSLongitude.values, d.GPSLatitude.values)
day = lambda s: dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
d['date'] = d.sess.str[:8].map(day)
site_of = lambda s: 'REU-ST-LEU' if s.startswith('REU-ST-LEU') else s
rows = []
for name, r in sorted(res.items()):
    o = r.get('ortho'); site = site_of(r['site'])
    if not o or 'outline' not in o: continue
    fd = day(name)
    g = d[(d.site == site) & ((d.date - fd).map(lambda t: abs(t.days)) <= MAXD)]
    row = dict(flight=name, site=r['site'], sessions=g.sess.nunique(), frames=len(g))
    A = np.load(f'{C5}/head/{name}_alpha.npy') > 0; T = Affine(*o['outline']['transform']); Ti = ~T
    if len(g):
        c, rr = Ti * (g.x.values, g.y.values)
        ok = (rr >= 0) & (rr < A.shape[0]) & (c >= 0) & (c < A.shape[1])
        ins = np.zeros(len(g), bool); ins[ok] = A[rr[ok].astype(int), c[ok].astype(int)]
        g = g[ins]
    row['frames_in'] = len(g); row['sessions_in'] = g.sess.nunique() if len(g) else 0
    if len(g):
        x0, y1 = g.x.min()-50, g.y.max()+50
        nx, ny = int((g.x.max()+50-x0)/CELL)+1, int((y1-(g.y.min()-50))/CELL)+1
        occ = np.ones((ny, nx), bool); occ[((y1-g.y)/CELL).astype(int), ((g.x-x0)/CELL).astype(int)] = False
        lab = distance_transform_edt(occ)*CELL <= GAP
        jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
        ac, ar = Ti * ((x0+(jj+.5)*CELL).ravel(), (y1-(ii+.5)*CELL).ravel())
        m = np.zeros(ac.shape, bool); ok = (ar >= 0) & (ar < A.shape[0]) & (ac >= 0) & (ac < A.shape[1])
        m[ok] = A[ar[ok].astype(int), ac[ok].astype(int)]
        both = lab & m.reshape(lab.shape); row['labelled_ha'] = round(both.sum()*CELL**2/1e4, 2)
        for wm in (20, 40):
            k = int(wm/CELL); H, W = (ny//k)*k, (nx//k)*k
            f = both[:H,:W].reshape(H//k, k, W//k, k).mean(axis=(1,3)); row[f'w{wm}_80'] = int((f >= .8).sum())
    rows.append(row); print(row, flush=True)
R = pd.DataFrame(rows).fillna(0); R.to_csv(f'c5_days{MAXD}.csv', index=False)
