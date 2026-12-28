"""C5 part 2: how much labelled boat data each orthophoto really covers (its alpha outline).

Usage: python c5_coverage.py C5_DIR metadata_images.parquet metadata_multilabel_predictions.parquet
Boat frames: ASV, GPS fix 1, not predicted Useless/Blurred (as in data plan §2c). Labelled = within
1.5 m (value.max_gap_m) of such a frame, on a 0.5 m grid. Windows: non-overlapping grid squares of
20 m and 40 m with >= 50 % / >= 80 % of their area labelled AND inside the orthophoto.
"""
import sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
from rasterio.warp import transform as rtransform
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt, map_coordinates

C5, IMG, PRED = sys.argv[1:4]
CELL, GAP = 0.5, 1.5
res = json.load(open(f'{C5}/c5_results.json'))
d = pq.read_table(IMG, columns=['relative_file_path', 'FileName', 'GPSLatitude', 'GPSLongitude', 'GPSFix']).to_pandas()
d['sess'] = d.relative_file_path.fillna('').str.split('/').str[0]
d = d[d.sess.str.contains('_ASV-') & (d.GPSFix == 1)].dropna(subset=['GPSLatitude'])
d['site'] = d.sess.str.split('_').str[1]
p = pq.read_table(PRED).to_pandas()
cols = [c for c in p.columns if c in ('Useless', 'Blurred')]
key = 'FileName' if 'FileName' in p.columns else p.columns[0]
bad = set(p.loc[p[cols].max(axis=1) > 0, key]) if cols else set()
d = d[~d.FileName.isin(bad)]
x, y = rtransform('EPSG:4326', 'EPSG:32740', d.GPSLongitude.values, d.GPSLatitude.values)
d['x'], d['y'] = x, y
print('usable boat frames', len(d), 'dropped useless/blurred', len(bad), 'pred columns', cols, flush=True)

site_of = lambda s: 'REU-ST-LEU' if s.startswith('REU-ST-LEU') else s
labelled = {}   # per site: grid of labelled cells
for site, g in d.groupby('site'):
    if site not in ('REU-ST-LEU', 'REU-TROU-DEAU', 'REU-HERMITAGE', 'REU-TESSIER', 'REU-LA-SALINE'): continue
    x0, y1 = g.x.min() - 50, g.y.max() + 50
    nx, ny = int((g.x.max() + 50 - x0) / CELL) + 1, int((y1 - (g.y.min() - 50)) / CELL) + 1
    occ = np.ones((ny, nx), bool)
    occ[((y1 - g.y) / CELL).astype(int), ((g.x - x0) / CELL).astype(int)] = False
    lab = distance_transform_edt(occ) * CELL <= GAP
    labelled[site] = (x0, y1, lab, g)
    print(site, 'frames', len(g), 'labelled ha', round(lab.sum() * CELL**2 / 1e4, 2), flush=True)

rows = []
for name, r in sorted(res.items()):
    site = site_of(r['site']); o = r.get('ortho'); row = dict(flight=name, site=r['site'], versions=r['n_versions'],
        has_ortho=bool(o), ortho_GB=round(r.get('zip', {}).get('file_size', 0) / 1e9, 2))
    if o:
        row.update(cm_px=round(o['res'][0] * 100, 2), crs=o['crs'], w_m=round(o['width'] * o['res'][0]), h_m=round(o['height'] * o['res'][1]))
    if o and 'outline' in o and site in labelled:
        A = np.load(f'{C5}/head/{name}_alpha.npy') > 0
        T = Affine(*o['outline']['transform']); Ti = ~T
        x0, y1, lab, g = labelled[site]
        c, rr = Ti * (g.x.values, g.y.values)
        inside = (rr >= 0) & (rr < A.shape[0]) & (c >= 0) & (c < A.shape[1])
        ins = np.zeros(len(g), bool); ins[inside] = A[rr[inside].astype(int), c[inside].astype(int)]
        # labelled grid cells inside the orthophoto
        jj, ii = np.meshgrid(np.arange(lab.shape[1]), np.arange(lab.shape[0]))
        cx, cy = x0 + (jj + .5) * CELL, y1 - (ii + .5) * CELL
        ac, ar = Ti * (cx.ravel(), cy.ravel())
        inA = np.zeros(ac.shape, bool); ok = (ar >= 0) & (ar < A.shape[0]) & (ac >= 0) & (ac < A.shape[1])
        inA[ok] = A[ar[ok].astype(int), ac[ok].astype(int)]
        both = lab & inA.reshape(lab.shape)
        row.update(boat_frac=round(ins.mean(), 3), frames_in=int(ins.sum()), labelled_ha=round(both.sum() * CELL**2 / 1e4, 2),
                   ortho_ha=round(A.sum() * abs(T.a * T.e) / 1e4, 1))
        for wm in (20, 40):
            k = int(wm / CELL); H, W = (both.shape[0] // k) * k, (both.shape[1] // k) * k
            frac = both[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
            row[f'w{wm}_50'] = int((frac >= .5).sum()); row[f'w{wm}_80'] = int((frac >= .8).sum())
    rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(f'{C5}/c5_coverage.csv', index=False)
pd.set_option('display.width', 250)
print(R.drop(columns=['crs']).to_string(index=False))
# site totals: union of all flights' orthophotos
for site, (x0, y1, lab, g) in labelled.items():
    U = np.zeros_like(lab)
    for name, r in res.items():
        o = r.get('ortho')
        if site_of(r['site']) != site or not o or 'outline' not in o: continue
        A = np.load(f'{C5}/head/{name}_alpha.npy') > 0; Ti = ~Affine(*o['outline']['transform'])
        jj, ii = np.meshgrid(np.arange(lab.shape[1]), np.arange(lab.shape[0]))
        ac, ar = Ti * ((x0 + (jj + .5) * CELL).ravel(), (y1 - (ii + .5) * CELL).ravel())
        ok = (ar >= 0) & (ar < A.shape[0]) & (ac >= 0) & (ac < A.shape[1]); m = np.zeros(ac.shape, bool)
        m[ok] = A[ar[ok].astype(int), ac[ok].astype(int)]; U |= m.reshape(lab.shape)
    both = lab & U; out = [site, round(lab.sum() * CELL**2 / 1e4, 2), round(both.sum() * CELL**2 / 1e4, 2)]
    for wm in (20, 40):
        k = int(wm / CELL); H, W = (both.shape[0] // k) * k, (both.shape[1] // k) * k
        frac = both[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3)); out += [int((frac >= .5).sum()), int((frac >= .8).sum())]
    print('SITE', *out)
