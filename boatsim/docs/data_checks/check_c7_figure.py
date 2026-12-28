"""C7 figure: (a) along-track footprint H vs echosounder depth, (b) one frame pair with matched motion.

Usage: python c7_figure.py c7/c7_pairs.csv c7 OUT.png
"""
import sys, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

pairs_csv, root, out = sys.argv[1:4]
R = pd.read_csv(pairs_csv)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'20231018_REU-ST-LEU_ASV-1_01': '#257de0', '20231110_REU-ST-LEU_ASV-1_04': '#f47230'}
LAB = {'20231018_REU-ST-LEU_ASV-1_01': '18 Oct 2023 (ASV-1_01)', '20231110_REU-ST-LEU_ASV-1_04': '10 Nov 2023 (ASV-1_04)'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
for s, g in R.groupby('session'):
    ax.scatter(g.depth, g.H, s=36, color=COL[s], edgecolor='white', linewidth=1.2, label=LAB[s], zorder=3)
d = np.linspace(0, 4.6, 10)
med = np.median(R.H / R.depth)
ax.plot(d, med * d, color=INK, lw=2, zorder=2)
ax.text(4.45, med * 4.45 + 0.08, f'measured: H = {med:.2f}·d', ha='right', va='bottom', color=INK)
ax.plot(d, 0.78 * d, color=INK2, lw=2, ls=(0, (4, 3)), zorder=2)
ax.text(4.45, 0.78 * 4.45 - 0.1, 'plan estimate: 0.78·d', ha='right', va='top', color=INK2)
ax.set_xlim(0, 4.6); ax.set_ylim(0, 5.2)
ax.set_xlabel('echosounder depth under the boat d = −GPSAltitude (m)')
ax.set_ylabel('measured along-track footprint H (m)')
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc='upper left', title='boat session, St-Leu', title_fontsize=9)
ax.set_title(f'(a) Footprint vs depth, {len(R)} frame pairs', loc='left', fontsize=11)

# (b) example pair from the deeper session, around the median ratio
g = R[R.session == '20231110_REU-ST-LEU_ASV-1_04'].copy(); g['dev'] = (g.H / g.depth - med).abs() + ((g.n_inl < 80) | (g.rot_deg.abs() > 1.5) | (g.r_max < 1000)) * 9
r = g.sort_values('dev').iloc[0]
P = pd.read_csv(f'{root}/{r.session}/pairs.csv').set_index('f1')
f2 = P.loc[r.f1, 'f2']
a = cv2.imread(f'{root}/{r.session}/{r.f1}'); b = cv2.imread(f'{root}/{r.session}/{f2}')
ga = cv2.cvtColor(cv2.resize(a, (1920, 1080)), cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(cv2.resize(b, (1920, 1080)), cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create(6000); k1, d1 = sift.detectAndCompute(ga, None); k2, d2 = sift.detectAndCompute(gb, None)
mm = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
u1 = np.float32([k1[m.queryIdx].pt for m in mm]); u2 = np.float32([k2[m.trainIdx].pt for m in mm])
_, inl = cv2.estimateAffinePartial2D(u1, u2, method=cv2.RANSAC, ransacReprojThreshold=6.0)
inl = inl.ravel().astype(bool)
bx.imshow(cv2.cvtColor(cv2.resize(a, (1920, 1080)), cv2.COLOR_BGR2RGB))
for p, q in zip(u1[inl], u2[inl]):
    bx.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', color='#ffffff', lw=1.1, mutation_scale=8))
bx.set_xticks([]); bx.set_yticks([])
bx.set_title(f'(b) Seafloor motion between two frames 0.33 s apart (d = {r.depth:.2f} m)', loc='left', fontsize=11)
bx.set_xlabel(f'{r.f1}\nGPS step {r.step:.2f} m, {inl.sum()} matched points (frame 1 → 2): '
              f'H = {r.H:.2f} m along track, W = {r.W:.2f} m across', fontsize=9, color=INK2)
fig.suptitle('C7: GoPro footprint underwater, measured from consecutive boat frames + PPK GPS', x=0.01, ha='left', fontsize=12)
fig.tight_layout(); fig.savefig(out, dpi=110); print('saved', out, r.f1)
