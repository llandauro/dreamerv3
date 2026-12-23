"""C5 figure: real orthophoto outlines (alpha band of a small overview) over the usable boat frames.

Usage: python c5_figure.py C5_DIR metadata_images.parquet OUT.png
"""
import sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
from rasterio.warp import transform as rtransform
from rasterio.transform import Affine
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

C5, IMG, out = sys.argv[1:4]
res = json.load(open(f'{C5}/c5_results.json')); cov = pd.read_csv(f'{C5}/c5_coverage.csv').set_index('flight')
d = pq.read_table(IMG, columns=['relative_file_path', 'GPSLatitude', 'GPSLongitude', 'GPSFix']).to_pandas()
d['sess'] = d.relative_file_path.fillna('').str.split('/').str[0]
d = d[d.sess.str.contains('_ASV-') & (d.GPSFix == 1)].dropna(subset=['GPSLatitude'])
d['site'] = d.sess.str.split('_').str[1]
INK, INK2 = '#191919', '#666666'; BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9a9a9a'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})
fig, axes = plt.subplots(1, 2, figsize=(13, 7.4), gridspec_kw=dict(width_ratios=[0.75, 1.25]))
for ax, site, title in zip(axes, ['REU-ST-LEU', 'REU-TROU-DEAU'], ['St-Leu (train)', "Trou d'Eau (eval)"]):
    g = d[d.site == site].sample(frac=0.05, random_state=0)
    x, y = rtransform('EPSG:4326', 'EPSG:32740', g.GPSLongitude.values, g.GPSLatitude.values)
    x0, y0 = np.min(x), np.min(y)
    n_cov = n_oth = 0; xs, ys = [np.min(x) - x0, np.max(x) - x0], [np.min(y) - y0, np.max(y) - y0]
    for name, r in sorted(res.items()):
        if not r['site'].startswith(site) or 'ortho' not in r: continue
        o = r['ortho']; A = np.load(f'{C5}/head/{name}_alpha.npy') > 0; T = Affine(*o['outline']['transform'])
        cols, rows = np.meshgrid(np.arange(A.shape[1]) + .5, np.arange(A.shape[0]) + .5)
        X, Y = T * (cols, rows)
        covering = cov.loc[name, 'boat_frac'] >= 0.25
        n_cov += covering; n_oth += not covering
        xs += [X[A].min() - x0, X[A].max() - x0]; ys += [Y[A].min() - y0, Y[A].max() - y0]
        ax.contour(X - x0, Y - y0, A.astype(float), levels=[0.5], colors=[ORANGE if covering else GRAY],
                   linewidths=1.6 if covering else 0.9, zorder=3 if covering else 2)
    ax.scatter(np.array(x) - x0, np.array(y) - y0, s=1, color=BLUE, alpha=0.5, lw=0, zorder=4)
    ax.set_xlim(min(xs) - 20, max(xs) + 20); ax.set_ylim(min(ys) - 20, max(ys) + 20)
    ax.set_aspect('equal'); ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_title(f'{title}\n{n_cov + n_oth} drone flights, {n_cov} hold ≥ 25 % of the boat frames', loc='left', fontsize=11)
handles = [Line2D([], [], marker='o', ls='', color=BLUE, ms=4, label='boat frame, GPS fixed (5 % sample)'),
           Line2D([], [], color=ORANGE, lw=1.6, label='orthophoto outline, flight holds ≥ 25 % of the site\'s frames'),
           Line2D([], [], color=GRAY, lw=0.9, label='orthophoto outline, other flight')]
fig.legend(handles=handles, loc='lower center', ncol=1, frameon=False)
fig.suptitle('C5: every drone flight has an orthophoto on Zenodo; outlines from each file\'s own alpha band (EPSG:32740)',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(out, dpi=110); print('saved', out)
