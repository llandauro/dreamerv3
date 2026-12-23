"""Check C6 (data plan §2b): what the boat depth values mean.

Usage: python check_c6_depth.py METADATA.zip PROCESSED_DATA_BATHY.zip
Both from one boat session's Zenodo record (run 22 Dec 2026 on 20231018_REU-ST-LEU_ASV-1_01,
record 11409760). Shows that
  1. Depth_corr = (Alt - Geoid_alt) - 0.45 - 1.04 * |Depth| * cos(roll) cos(pitch), i.e. the seafloor
     elevation above the RAR07 geoid (about mean sea level), not depth below the boat; the constants
     are offset_ant_beam.z and dpth_coeff in the session's prog_config.json;
  2. each frame's GPSAltitude is the raw echosounder Depth interpolated at the frame time.
"""
import sys, json, zipfile
import numpy as np, pandas as pd

meta_zip, bathy_zip = sys.argv[1:3]
zb = zipfile.ZipFile(bathy_zip)
b = pd.read_csv(zb.open([n for n in zb.namelist() if n.endswith('bathy_preproc.csv')][0])).sort_values('timestamp')
cfg = json.load(zb.open([n for n in zb.namelist() if n.endswith('bathy_preproc.csv.metadata')][0]))['bathy']
print('bathy settings:', {k: cfg[k] for k in ('offset_ant_beam', 'dpth_coeff', 'max_angle', 'use_geoid', 'geoid_path')})

# 1. Depth_corr from its parts
tilt = np.cos(np.deg2rad(b.Roll)) * np.cos(np.deg2rad(b.Pitch))
surf = b.Alt - b.Geoid_alt                                   # antenna height above the geoid
pred = surf + cfg['offset_ant_beam']['z'] - cfg['dpth_coeff'] * b.Depth.abs() * tilt
e = b.Depth_corr - pred
print(f'{len(b)} echosounder samples; Depth_corr - model: mean {e.mean()*1e3:.1f} mm, sd {e.std()*1e3:.1f} mm, max |{e.abs().max()*1e3:.1f}| mm')
A = np.c_[surf, b.Depth.abs() * tilt, np.ones(len(b))]
c = np.linalg.lstsq(A, b.Depth_corr, rcond=None)[0]
print(f'free fit: Depth_corr = {c[0]:.4f} (Alt - Geoid) - {-c[1]:.4f} |Depth| cos + ({c[2]:.4f})')
print(f'antenna height above geoid over the session: {surf.min():.2f} to {surf.max():.2f} m; '
      f'median Depth_corr - Depth = {np.median(b.Depth_corr - b.Depth):.3f} m')

# 2. GPSAltitude of each frame vs raw Depth in time (frame clock = GPS time = UTC + leap seconds)
m = pd.read_csv(zipfile.ZipFile(meta_zip).open('metadata.csv'))
ft = pd.to_datetime(m.SubSecDateTimeOriginal.str.slice(0, 26), format='%Y:%m:%d %H:%M:%S.%f')
ft = ft.values.astype('datetime64[ns]').astype('int64') / 1e9
best = None
for off in np.arange(-60, 60.01, 0.05):
    dd = np.interp(ft + off, b.timestamp.values, b.Depth.values, left=np.nan, right=np.nan); g = ~np.isnan(dd)
    if g.sum() > 0.9 * len(m):
        err = np.mean(np.abs(dd[g] - m.GPSAltitude.values[g]))
        if best is None or err < best[0]: best = (err, off)
print(f'{len(m)} frames: GPSAltitude = raw Depth at the frame time, mean |difference| {best[0]*1e3:.1f} mm '
      f'at a clock offset of {best[1]:.2f} s (GPS leap seconds: 18)')
