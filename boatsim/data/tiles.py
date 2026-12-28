"""S8: cut a flight into map tiles and keep the tiles the simulator could use (data plan §5).

Tiles are squares of tiles.size_m on a grid of step size_m - overlap_m, anchored at multiples
of that step in the map CRS, so tiles of different flights over the same reef line up.

A tile is kept only if the simulator's own reset search (boatsim.maps.try_window) finds a
survey window of world.area_m with at least world.min_mapped_frac mapped (both from env.yaml).
best_window() below is a cheap copy of that search, run first on the coarse known area so the
orthophoto is read only for tiles that can pass: window centres at random mapped pixels, a
random angle when world.random_rotation, the mapped share read on a 64 x 64 grid of points;
points off the tile count as unmapped.
"""

import math

import numpy as np

CHECK_POINTS = 64  # points per side of the window when measuring its mapped share


def tile_origins(east_min, north_min, east_max, north_max, size_m, overlap_m):
  """Top-left corners (left, top) of every tile that touches the box."""
  step = size_m - overlap_m
  if step <= 0:
    raise ValueError('tiles.overlap_m must be smaller than tiles.size_m')
  lefts = np.arange(math.floor((east_min - size_m) / step) + 1,
                    math.floor(east_max / step) + 1) * step
  tops = np.arange(math.ceil(north_min / step),
                   math.ceil((north_max + size_m) / step)) * step
  return [(float(l), float(t)) for t in tops[::-1] for l in lefts
          if l < east_max and l + size_m > east_min
          and t > north_min and t - size_m < north_max]


def best_window(mapped, m_per_px, area_m, min_frac, tries, rotate, rng, stride=8):
  """Random search for a window with enough mapped area.

  Returns (found, best mapped share seen, (centre_x_m, centre_y_m, angle) of the best window).
  """
  h, w = mapped.shape
  ys, xs = np.nonzero(mapped[::stride, ::stride])
  if not len(ys):
    return False, 0.0, None
  offs = (np.arange(CHECK_POINTS) + 0.5) * area_m / CHECK_POINTS - area_m / 2
  dx, dy = np.meshgrid(offs, offs)
  best, best_pose = 0.0, None
  for _ in range(tries):
    k = rng.integers(len(ys))
    cx, cy = (np.array([xs[k], ys[k]]) * stride + rng.uniform(0, stride, 2)) * m_per_px
    angle = rng.uniform(0, 2 * np.pi) if rotate else 0.0
    c, s = math.cos(angle), math.sin(angle)
    cols = np.floor((cx + c * dx - s * dy) / m_per_px).astype(np.int64)
    rows = np.floor((cy + s * dx + c * dy) / m_per_px).astype(np.int64)
    ok = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    frac = float((mapped[np.clip(rows, 0, h - 1), np.clip(cols, 0, w - 1)] & ok).mean())
    if frac > best:
      best, best_pose = frac, (float(cx), float(cy), float(angle))
    if frac >= min_frac:
      return True, frac, best_pose
  return False, best, best_pose


def min_tile_m(world_cfg, footprint_max_m):
  """Smallest tile that holds any rotation of the window with its fence and footprint."""
  return (world_cfg.area_m + 2 * world_cfg.hard_boundary_m + footprint_max_m) * math.sqrt(2)
