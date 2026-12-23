"""Boat motion and depth from the Seatizen Atlas image index (env plan §12.1).

Usage: python measure_boat_motion.py metadata_images.parquet
metadata_images.parquet is in Zenodo record 18211765 (Seatizen Atlas v1.2.6).
Speed: 3 s baseline between frames with GPSFix 1 (PPK fixed). Turn rate: heading change
between consecutive 3 s baselines while moving > 0.3 m/s. Depth: -GPSAltitude (raw
echosounder depth under the boat, data plan C6). Boat (ASV) sessions at five Reunion sites.
Run 22 Dec 2026: 177 sessions, 1.17 M speed samples.
"""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
d=pq.read_table(sys.argv[1],columns=['relative_file_path','FileName','GPSLatitude','GPSLongitude','GPSAltitude','GPSDatetime','GPSFix']).to_pandas()
d['sess']=d.relative_file_path.fillna('').str.split('/').str[0]
d=d[d.sess.str.contains('_ASV-')]
d['site']=d.sess.str.split('_').str[1]
sites=['REU-ST-LEU','REU-TROU-DEAU','REU-HERMITAGE','REU-TESSIER','REU-LA-SALINE']
d=d[d.site.isin(sites)].copy()
d['t']=pd.to_datetime(d.GPSDatetime,errors='coerce',format='mixed')
d=d.dropna(subset=['t','GPSLatitude']).sort_values(['sess','t'])
print('ASV frames',len(d),'sessions',d.sess.nunique())
B=3.0  # s baseline
out=[]
for s,g in d.groupby('sess'):
    t=(g.t-g.t.iloc[0]).dt.total_seconds().values
    lat0=np.deg2rad(g.GPSLatitude.mean()); R=6371000
    x=np.deg2rad(g.GPSLongitude.values)*R*np.cos(lat0); y=np.deg2rad(g.GPSLatitude.values)*R
    q=g.GPSFix.values==1
    j=np.searchsorted(t,t+B)
    ok=(j<len(t)); i=np.nonzero(ok)[0]; j=j[ok]
    dtt=t[j]-t[i]; good=q[i]&q[j]&(np.abs(dtt-B)<0.4)
    i,j,dtt=i[good],j[good],dtt[good]
    vx=(x[j]-x[i])/dtt; vy=(y[j]-y[i])/dtt
    df=pd.DataFrame(dict(t=t[i],v=np.hypot(vx,vy),h=np.arctan2(vy,vx)))
    # turn rate between consecutive non-overlapping baselines
    k=np.searchsorted(df.t.values,df.t.values+B); okk=k<len(df)
    a=np.nonzero(okk)[0]; b=k[okk]; dtb=df.t.values[b]-df.t.values[a]
    gg=(np.abs(dtb-B)<0.4)&(df.v.values[a]>0.3)&(df.v.values[b]>0.3)
    tr=np.abs(np.angle(np.exp(1j*(df.h.values[b]-df.h.values[a]))))[gg]/dtb[gg]
    out.append((s,g.site.iloc[0],df.v.values,tr,-g.GPSAltitude.values,(t[-1]-t[0])/60))
V=np.concatenate([o[2] for o in out]); T=np.concatenate([o[3] for o in out])
print('speed n=%d  median %.2f p90 %.2f p99 %.2f'%(len(V),*np.quantile(V,[.5,.9,.99])), ' share <0.2 m/s %.2f'%(V<0.2).mean())
print('turn rate n=%d median %.3f p90 %.3f p99 %.3f rad/s'%(len(T),*np.quantile(T,[.5,.9,.99])))
for site in sites:
    oo=[o for o in out if o[1]==site]
    if not oo: continue
    v=np.concatenate([o[2] for o in oo]); z=np.concatenate([o[4] for o in oo]); z=z[(z>0)&(z<30)]
    print(f'{site:14s} sess {len(oo):2d} minutes {sum(o[5] for o in oo):6.0f} speed med {np.median(v) if len(v) else np.nan:.2f} p90 {np.quantile(v,.9) if len(v) else np.nan:.2f}  depth med {np.median(z) if len(z) else np.nan:.2f} p10 {np.quantile(z,.1) if len(z) else np.nan:.2f} p90 {np.quantile(z,.9) if len(z) else np.nan:.2f}')
