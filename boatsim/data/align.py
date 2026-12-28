"""S6: shift between the drone orthophoto and the boat positions (data plan §5, check C4).

Coral heads stand out from the sand around them in the drone image. Per pixel, take how far the
colour is from the local background (a median over align.background_m), smooth it
(align.blur_m), and correlate that with the boat frames' coral scores while shifting the boat
positions over ±align.search_m. The best shift is used only when its correlation clearly beats
every other local peak (align.min_peak_ratio) and it is at most align.max_shift_m; otherwise no shift
is applied and the flight is flagged. On the one pair checked by hand (C4) the best shift was 0.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, median_filter


def difference_map(rgb, imaged, grid_m, acfg):
  """How much each pixel differs from its surroundings: float32, NaN where not imaged."""
  img = rgb.astype(np.float32)
  k = max(1, int(round(acfg.background_grid_m / grid_m)))
  h, w = imaged.shape
  hk, wk = -(-h // k), -(-w // k)
  pad = ((0, hk * k - h), (0, wk * k - w))
  wts = np.pad(imaged.astype(np.float32), pad)
  blocks = np.stack([np.pad(img[..., c] * imaged, pad) for c in range(3)], -1)
  wsum = wts.reshape(hk, k, wk, k).sum((1, 3))
  bmean = blocks.reshape(hk, k, wk, k, 3).sum((1, 3)) / np.maximum(wsum, 1e-6)[..., None]
  size = max(3, int(round(acfg.background_m / (k * grid_m))) | 1)
  bg = np.stack([median_filter(bmean[..., c], size=size, mode='nearest')
                 for c in range(3)], -1)
  bg = np.repeat(np.repeat(bg, k, 0), k, 1)[:h, :w]
  diff = np.sqrt(((img - bg) ** 2).sum(-1)) * imaged
  sigma = acfg.blur_m / grid_m
  num = gaussian_filter(diff, sigma, mode='constant')
  den = gaussian_filter(imaged.astype(np.float32), sigma, mode='constant')
  out = np.where(imaged & (den > 1e-3), num / np.maximum(den, 1e-3), np.nan)
  return out.astype(np.float32)


def correlate_shifts(feat, cols, rows, score, grid_m, search_m, step_m):
  """Pearson r between score and feat at (cols, rows) + shift, for each shift.

  cols, rows: fractional pixel coordinates of the frames on feat's grid (centres at .5).
  Shifts are in metres east (dx) and north (dy). Returns dx, dy (1-D) and r (len(dy), len(dx)).
  """
  valid = np.isfinite(feat).astype(np.float32)
  f = np.nan_to_num(feat, nan=0.0)
  n = int(round(search_m / step_m))
  shifts = np.arange(-n, n + 1) * step_m
  r = np.full((len(shifts), len(shifts)), np.nan, np.float32)
  for i, dy in enumerate(shifts):
    for j, dx in enumerate(shifts):
      cc = cols + dx / grid_m - 0.5
      rr = rows - dy / grid_m - 0.5
      ok = map_coordinates(valid, [rr, cc], order=1, mode='constant', cval=0) > 0.99
      if ok.sum() < 3:
        continue
      v = map_coordinates(f, [rr[ok], cc[ok]], order=1, mode='constant')
      s = score[ok]
      if v.std() == 0 or s.std() == 0:
        continue
      r[i, j] = np.corrcoef(v, s)[0, 1]
  return shifts, shifts, r


def pick_shift(dx, dy, r, acfg):
  """Best shift, its peak ratio, and whether it is applied (with the reason if not)."""
  out = dict(applied=False, dx_m=0.0, dy_m=0.0)
  if not np.isfinite(r).any():
    return dict(out, reason='no_overlap', best_dx_m=None, best_dy_m=None,
                r_best=None, r_zero=None, peak_ratio=None)
  i, j = np.unravel_index(np.nanargmax(r), r.shape)
  best = float(r[i, j])
  # Second peak: the highest other local maximum at least peak_exclusion_m away. Not simply the
  # best value that far away: a broad peak's own slope would count as a rival (first Trou d'Eau
  # flight: one clear peak 2 m wide, ratio 1.18 by that rule).
  rf = np.nan_to_num(r, nan=-np.inf)
  local = (rf == maximum_filter(rf, size=3, mode='nearest')) & np.isfinite(r)
  gx, gy = np.meshgrid(dx, dy)
  far = local & (np.hypot(gx - dx[j], gy - dy[i]) > acfg.peak_exclusion_m)
  second = float(r[far].max()) if far.any() else np.nan
  ratio = (best / second if np.isfinite(second) and second > 0
           else float('inf') if best > 0 else 0.0)
  zero = float(r[np.argmin(np.abs(dy)), np.argmin(np.abs(dx))])
  info = dict(best_dx_m=float(dx[j]), best_dy_m=float(dy[i]), r_best=best,
              r_zero=zero, r_second=second, peak_ratio=ratio)
  if best <= 0:
    return dict(out, **info, reason='no_positive_peak')
  if ratio < acfg.min_peak_ratio:
    return dict(out, **info, reason='peak_unclear')
  if np.hypot(dx[j], dy[i]) > acfg.max_shift_m:
    return dict(out, **info, reason='shift_too_large')
  return dict(info, applied=True, dx_m=float(dx[j]), dy_m=float(dy[i]), reason='')
