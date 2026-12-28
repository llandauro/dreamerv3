"""S2: one boat session's METADATA.zip -> table of frames (data plan §5).

predictions_scores_gps.csv gives each frame's model scores per class, GPS position, course
(GPSTrack) and the raw echosounder depth (GPSAltitude, check C6). metadata.csv adds the GPS fix
quality (GPSfix) and the receiver's sigma (GPSsde, GPSsdn). Every frame is kept in the table, with
a 'drop' column naming why a frame is not used ('' = used), so the report can say why.
"""

import zipfile

import numpy as np
import pandas as pd

SCORES = 'predictions_scores_gps.csv'
META = 'metadata.csv'
META_COLS = ['FileName', 'GPSfix', 'GPSsde', 'GPSsdn']


def _member(z, name):
  hits = [n for n in z.namelist() if n.rsplit('/', 1)[-1] == name]
  return hits[0] if hits else None


def has_scores(path):
  with zipfile.ZipFile(path) as z:
    return _member(z, SCORES) is not None


def read_session(path, session):
  """All frames of one session, scores joined with fix and sigma."""
  with zipfile.ZipFile(path) as z:
    s = _member(z, SCORES)
    if s is None:
      raise FileNotFoundError(f'{path}: no {SCORES}')
    with z.open(s) as f:
      frames = pd.read_csv(f)
    m = _member(z, META)
    if m is not None:
      with z.open(m) as f:
        head = pd.read_csv(f, nrows=0).columns
      with z.open(m) as f:
        meta = pd.read_csv(f, usecols=[c for c in META_COLS if c in head])
      frames = frames.merge(meta.drop_duplicates('FileName'), on='FileName', how='left')
  frames.insert(0, 'session', session)
  return frames


def filter_frames(frames, lcfg, bad_classes=('Useless', 'Blurred')):
  """Set frames['drop'] to the first failed rule (labels.* in data.yaml), '' if kept."""
  drop = np.full(len(frames), '', object)

  def rule(mask, reason):
    mask = np.asarray(mask, bool) & (drop == '')
    drop[mask] = reason

  rule(frames.GPSLatitude.isna() | frames.GPSLongitude.isna(), 'no_gps')
  if 'GPSfix' in frames:
    rule(~frames.GPSfix.isin(list(lcfg.allowed_fix)), 'gps_fix')
  else:
    rule(np.ones(len(frames), bool), 'gps_fix')  # unknown fix quality is not trusted
  if 'GPSsde' in frames and 'GPSsdn' in frames:
    sigma = np.fmax(frames.GPSsde.to_numpy(float), frames.GPSsdn.to_numpy(float))
    rule(~(sigma <= lcfg.max_gps_sigma_m), 'gps_sigma')  # NaN sigma fails too
  bad = [c for c in bad_classes if c in frames]
  if bad:
    rule(frames[bad].max(axis=1) > lcfg.max_useless_score, 'useless')
  out = frames.copy()
  out['drop'] = drop
  return out


def drop_counts(frames):
  counts = frames['drop'].value_counts().to_dict()
  return {('kept' if k == '' else k): int(v) for k, v in counts.items()}
