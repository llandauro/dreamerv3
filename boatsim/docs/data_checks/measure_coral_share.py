"""Share of boat frames that show coral, per site (env plan §12.1).

Usage: python measure_coral_share.py metadata_multilabel_predictions.parquet metadata_images.parquet
Both files are in Zenodo record 18211765. The predictions are the Atlas 0/1 labels
(precision 1.00, recall 0.84 on human labels, data plan C1). Coral = any live-coral class
(Acropora_*, Non-acropora_* except Coral_free, Living_coral). Run 22 Dec 2026.
"""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
f=pq.ParquetFile(sys.argv[1]); cols=f.schema_arrow.names
cls=[c for c in cols if c.startswith('Acropora_') or (c.startswith('Non-acropora_') and c!='Non-acropora_Coral_free') or c=='Living_coral']; print(cls)
key=[c for c in cols if c in ('FileName','relative_file_path')]
p=f.read(columns=key+cls+[c for c in ('Useless',) if c in cols]).to_pandas()
print(key, len(cls), 'Useless' in cols, len(p))
m=pq.read_table(sys.argv[2],columns=['FileName','relative_file_path','GPSFix']).to_pandas()
m['sess']=m.relative_file_path.fillna('').str.split('/').str[0]
p=p.merge(m[['FileName','sess','GPSFix']],on='FileName')
p=p[p.sess.str.contains('_ASV-')]; p['site']=p.sess.str.split('_').str[1]
if 'Useless' in p: p=p[p.Useless<0.5]
print('values',sorted(p[cls[0]].dropna().unique())[:5]); p['coral']=p[cls].max(axis=1)>=0.5
print(p.groupby('site').coral.agg(['mean','size']).loc[lambda x:x.index.isin(['REU-ST-LEU','REU-TROU-DEAU','REU-HERMITAGE','REU-TESSIER','REU-LA-SALINE'])].round(2))
