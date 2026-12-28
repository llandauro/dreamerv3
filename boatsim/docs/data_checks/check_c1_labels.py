"""C1 again, on every human-labelled boat frame: how well the model's coral scores match people.

Usage:
  python check_c1_labels.py session_doi.csv metadata_multilabel_annotation.parquet data.yaml CACHE_DIR OUT.csv

Takes every ASV frame in the Atlas human annotations, fetches each session's METADATA.zip once from
Zenodo (about 1-8 MB, cached in CACHE_DIR), and reads predictions_scores_gps.csv. Model coral score =
max of the class scores with weight 1 in data.yaml value.classes. Human coral = any hard-coral class,
Living_coral or Bleached_coral marked present (Bleached counts, as in data.yaml since 22 Dec 2026).
Frames in the model's own train/val split are reported apart: they say nothing about accuracy.
"""
import sys, os, io, json, time, zipfile, urllib.request
import numpy as np, pandas as pd, pyarrow.parquet as pq, yaml

IDX, ANN, CFG, CACHE, OUT = sys.argv[1:6]
UA, WAIT = 'boatsim-data/0.1', 1.0
os.makedirs(CACHE, exist_ok=True)
_last = [0.0]


def get(url):
    for k in range(5):
        time.sleep(max(0, WAIT - (time.time() - _last[0])))
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': UA}), timeout=120) as r:
                return r.read()
        except Exception as e:
            print('  retry', k, e, flush=True); time.sleep(15 * 2 ** k)
    raise RuntimeError(url)


def metadata_zip(sess, doi):
    path = f'{CACHE}/{sess}.zip'
    if os.path.exists(path):
        return path
    rid = doi.rsplit('.', 1)[1]
    rec = json.loads(get(f'https://zenodo.org/api/records/{rid}'))
    vers = json.loads(get(f"https://zenodo.org/api/records/{rec['id']}/versions?size=25&allversions=true"))
    for h in sorted(vers['hits']['hits'], key=lambda h: h['created'], reverse=True):
        f = [f for f in h.get('files', []) if f['key'] == 'METADATA.zip']
        if f:
            open(path, 'wb').write(get(f[0]['links']['self']))
            return path
    raise RuntimeError(f'no METADATA.zip for {sess}')


cfg = yaml.safe_load(open(CFG))['datasets']['seatizen']['value']
model_cls = [c for c, w in cfg['classes'].items() if w > 0]
a = pq.read_table(ANN).to_pandas()
a = a[a.FileName.str.contains('_ASV-')].copy()
hum_cls = [c for c in a.columns if (c.startswith(('Acropora', 'Non-acropora', 'Coral_')) and c != 'Non-acropora_Coral_free')
           or c in ('Living_coral', 'Millepora', 'Bleached_coral')]
a['coral_h'] = (a[hum_cls].fillna(0).max(axis=1) > 0).astype(int)
a['sess'] = a.FileName.str.extract(r'^(\d{8}_[^_]+_ASV-[^_]+_\d+)')[0]
a['site'] = a.sess.str.split('_').str[1].str.upper()
split = {}
for s in ('train', 'val', 'test'):
    f = os.path.join(os.path.dirname(IDX), f'{s}_labels.csv')
    if os.path.exists(f):
        for n in pd.read_csv(f, usecols=[0]).iloc[:, 0]:
            split[os.path.basename(str(n))] = s
a['split'] = a.FileName.map(split).fillna('not in split')
idx = pd.read_csv(IDX).set_index('session_name')

scores = []
for sess in sorted(a.sess.unique()):
    z = zipfile.ZipFile(metadata_zip(sess, idx.loc[sess, 'session_doi']))
    m = [n for n in z.namelist() if n.endswith('predictions_scores_gps.csv')][0]
    p = pd.read_csv(io.BytesIO(z.read(m)))
    p['coral_p'] = p[[c for c in model_cls if c in p.columns]].max(axis=1)
    scores.append(p[['FileName', 'coral_p']])
    print(sess, 'scored frames', len(p), flush=True)
a = a.merge(pd.concat(scores), on='FileName', how='left')
a[['FileName', 'site', 'split', 'coral_h', 'coral_p']].to_csv(OUT, index=False)


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float('nan')
    return float((pos.values[:, None] > neg.values[None, :]).mean() + .5 * (pos.values[:, None] == neg.values[None, :]).mean())


def report(g, name):
    g = g.dropna(subset=['coral_p'])
    y, s = g.coral_h, g.coral_p
    line = f'{name:28s} n {len(g):3d}  coral {int(y.sum()):3d}  no coral {int((1 - y).sum()):3d}  AUC {auc(y, s):.2f}'
    for t in (0.2, 0.3, 0.5):
        tp = ((s >= t) & (y == 1)).sum(); fp = ((s >= t) & (y == 0)).sum()
        line += f' | {t}: recall {tp / max(1, y.sum()):.2f}, false {fp}/{int((1 - y).sum())}'
    print(line)


fair = a[a.split.isin(['not in split', 'test'])]
print('\nFrames the model never trained on (not in split, or test split):')
for site, g in fair.groupby('site'):
    report(g, site)
report(fair, 'ALL fair frames')
report(fair[fair.site.isin(['REU-ST-LEU', 'REU-TROU-DEAU'])], 'St-Leu + Trou d\'Eau (old C1)')
report(fair[~fair.site.isin(['REU-ST-LEU', 'REU-TROU-DEAU'])], 'other sites')
print('\nModel train/val frames (biased, for reference):')
report(a[a.split.isin(['train', 'val'])], 'train+val')
