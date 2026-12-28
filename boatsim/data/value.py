"""S7: value layer (what counts as coral, data plan §7) and the depth layer spread (S3/S7).

Frames are points with a value; each is spread with a Gaussian and the layer is the weighted
mean per pixel. The spreading runs on a coarse grid (value.grid_m), far finer than the spread
(σ 0.5-1 m), and is then interpolated onto the map grid.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def coral_score(frames, vcfg):
  """Combined weighted coral score per frame (value.classes, value.combine)."""
  cols = [c for c, w in vcfg.classes.items() if w and c in frames]
  missing = [c for c, w in vcfg.classes.items() if w and c not in frames]
  if missing:
    raise KeyError(f'value.classes not in the frame table: {missing}')
  if not cols:
    return np.zeros(len(frames), np.float32)
  scores = np.stack([frames[c].to_numpy(np.float32) * float(vcfg.classes[c])
                     for c in cols], -1)
  if vcfg.combine == 'max':
    return scores.max(-1)
  if vcfg.combine == 'sum':
    return np.clip(scores.sum(-1), 0, 1)
  raise ValueError(f"value.combine must be 'max' or 'sum', got {vcfg.combine!r}")


def frame_value(frames, vcfg):
  """Each frame's worth in [0, 1] (value.use, value.label_threshold)."""
  score = coral_score(frames, vcfg)
  if vcfg.use == 'label':
    return (score >= vcfg.label_threshold).astype(np.float32)
  if vcfg.use == 'score':
    return np.clip(score, 0, 1).astype(np.float32)
  raise ValueError(f"value.use must be 'label' or 'score', got {vcfg.use!r}")


def splat(cols, rows, values, shape, sigma_px):
  """Gaussian-weighted mean of point values on a grid.

  cols, rows: fractional pixel coordinates (centre of pixel 0 at 0.5). Points are binned to
  the nearest pixel. Returns (mean, weight); mean is 0 where weight is 0.
  """
  h, w = shape
  num = np.zeros(shape, np.float64)
  den = np.zeros(shape, np.float64)
  c = np.floor(cols).astype(np.int64)
  r = np.floor(rows).astype(np.int64)
  ok = (c >= 0) & (c < w) & (r >= 0) & (r < h) & np.isfinite(values)
  np.add.at(num, (r[ok], c[ok]), values[ok])
  np.add.at(den, (r[ok], c[ok]), 1.0)
  num = gaussian_filter(num, sigma_px, mode='constant', truncate=4.0)
  den = gaussian_filter(den, sigma_px, mode='constant', truncate=4.0)
  # Weights below this are float noise from the filter's far tail.
  tiny = 1e-6
  mean = np.where(den > tiny, num / np.maximum(den, tiny), 0.0)
  return mean.astype(np.float32), den.astype(np.float32)


def known_area(cols, rows, shape, max_gap_px):
  """Pixels within max_gap_px of at least one point."""
  h, w = shape
  occ = np.ones(shape, bool)
  c = np.floor(cols).astype(np.int64)
  r = np.floor(rows).astype(np.int64)
  ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
  if not ok.any():
    return np.zeros(shape, bool)
  occ[r[ok], c[ok]] = False
  return distance_transform_edt(occ) <= max_gap_px


def to_fine(coarse, coarse_m, fine_shape, fine_m, order=1):
  """Interpolate a coarse layer onto a finer grid with the same top-left corner.

  order 1: bilinear (separable); order 0: nearest.
  """
  def axis(n_fine, n_coarse):
    x = (np.arange(n_fine) + 0.5) * fine_m / coarse_m - 0.5
    if order == 0:
      i = np.clip(np.floor(x + 0.5).astype(np.int64), 0, n_coarse - 1)
      return i, None
    x = np.clip(x, 0, n_coarse - 1)
    i0 = np.minimum(np.floor(x).astype(np.int64), max(0, n_coarse - 2))
    t = (x - i0).astype(np.float32)
    return i0, t

  h, w = fine_shape
  ri, rt = axis(h, coarse.shape[0])
  ci, ct = axis(w, coarse.shape[1])
  if order == 0:
    return coarse[ri][:, ci]
  a = coarse.astype(np.float32)
  if a.shape[1] > 1:
    a = a[:, ci] * (1 - ct) + a[:, np.minimum(ci + 1, a.shape[1] - 1)] * ct
  else:
    a = a[:, np.zeros(w, np.int64)]
  if a.shape[0] > 1:
    a = (a[ri] * (1 - rt)[:, None]
         + a[np.minimum(ri + 1, a.shape[0] - 1)] * rt[:, None])
  else:
    a = a[np.zeros(h, np.int64)]
  return a
