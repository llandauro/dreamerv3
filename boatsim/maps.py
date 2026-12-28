"""Map library and survey windows.

At each reset the library picks a map from the split, then a square survey
window of world.area_m at a random position and (optionally) angle, with at
least world.min_mapped_frac mapped seafloor. The window is resampled once into
a window-aligned raster at the map's own resolution (env plan §12.2 B), so the
rest of the episode reads plain arrays. A 2x pyramid of the rgb raster is built
too, as deep as the camera needs to average a finer map (camera.py).

Window frame (used by every other module): metres, x to the right, y down,
origin at the top-left corner of the survey area. The area is
[0, area_m] x [0, area_m]. The raster extends margin_px pixels beyond the
area on every side, so raster pixel (r, c) has its centre at
((c + 0.5) * res - margin_m, (r + 0.5) * res - margin_m).
"""

import collections
import dataclasses
import math

import numpy as np

from boatsim.sources import make_source


@dataclasses.dataclass
class Window:
  rgb: np.ndarray       # (N, N, 3) uint8, outside the map = world.outside_rgb
  mapped: np.ndarray    # (N, N) bool
  value: np.ndarray     # (N, N) float32, 0 where unmapped
  res: float            # metres per raster pixel
  margin_px: int        # raster pixels outside the survey area, per side
  area_px: int          # raster pixels across the survey area
  map_name: str
  centre_m: np.ndarray  # window centre in map metres
  angle: float          # window rotation (rad) relative to the map
  depth: np.ndarray = None   # (N, N) float32 metres, NaN = unknown; None = map has none
  levels: list = None   # rgb pyramid: levels[k] has pixels res * 2**k; [rgb] if None

  def __post_init__(self):
    if self.levels is None:
      self.levels = [self.rgb]

  @property
  def margin_m(self):
    return self.margin_px * self.res

  def inner(self, array):
    """The part of a raster array that covers the survey area."""
    m, a = self.margin_px, self.area_px
    return array[m:m + a, m:m + a]

  def to_px(self, xy):
    """Window metres (..., 2) -> raster pixel indices (..., 2) as (col, row)."""
    return np.floor((np.asarray(xy) + self.margin_m) / self.res).astype(np.int64)


class MapLibrary:

  def __init__(self, cfg, split):
    self.cfg = cfg
    self.split = split
    self.source = make_source(cfg, split)
    self._cache = collections.OrderedDict()

  @property
  def names(self):
    return self.source.names()

  def get(self, name):
    if name in self._cache:
      self._cache.move_to_end(name)
      return self._cache[name]
    world = self.source.load_map(name)
    self._cache[name] = world
    while len(self._cache) > max(1, self.cfg.world.map_cache_size):
      self._cache.popitem(last=False)
    return world

  def sample_window(self, rng):
    """A random window with enough mapped seafloor, from a random map."""
    names = self.names
    tried = []
    for _ in range(len(names) * 2 + 1):
      name = names[rng.integers(len(names))]
      window = self._try_map(self.get(name), name, rng)
      if window is not None:
        return window
      tried.append(name)
    raise RuntimeError(
        f'no survey window with world.min_mapped_frac '
        f'{self.cfg.world.min_mapped_frac} found in {len(set(tried))} maps of '
        f'split {self.split!r} after world.window_tries each. Maps may be '
        'smaller than world.area_m or mostly unmapped')

  def _try_map(self, world, name, rng):
    return try_window(self.cfg, world, name, rng)


def window_geometry(cfg, res):
  """(margin_px, area_px, window_px) of a window raster at res m/px."""
  margin_px = int(math.ceil(cfg.derived.margin_m / res)) + 1
  area_px = int(math.ceil(cfg.world.area_m / res - 1e-6))
  return margin_px, area_px, area_px + 2 * margin_px


def pyramid_depth(cfg, res):
  """How many 2x averaging levels the camera needs over a res m/px raster
  (for its largest footprint)."""
  ratio = cfg.derived.camera_max_m_per_px / res
  return max(0, int(math.floor(math.log2(ratio) + 1e-6))) if ratio > 1 else 0


def build_pyramid(rgb, depth):
  """[rgb, rgb/2, rgb/4, ...]: each level the 2x2 mean of the one before."""
  levels = [rgb]
  for _ in range(depth):
    a = levels[-1]
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w].astype(np.uint16)
    a = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] + 2) // 4
    levels.append(a.astype(np.uint8))
  return levels


def try_window(cfg, world, name, rng):
  """One random survey window on world, or None after world.window_tries.

  Public so the data pipeline can run the same check on its tiles (data
  plan S8).
  """
  res = world.m_per_px
  area_m = cfg.world.area_m
  margin_px, area_px, n = window_geometry(cfg, res)
  # Window raster pixel centres, relative to the window centre (metres).
  offs = (np.arange(n) + 0.5) * res - margin_px * res - area_m / 2
  # A coarse grid over the survey area only, for the quick mapped check.
  step = max(1, area_px // 64)
  inner = slice(margin_px, margin_px + area_px, step)
  h, w = world.mapped.shape
  # Candidate centres: random mapped pixels (works for sparse masks too).
  ys, xs = np.nonzero(world.mapped[::8, ::8])
  if not len(ys):
    return None
  for _ in range(cfg.world.window_tries):
    k = rng.integers(len(ys))
    centre = (np.array([xs[k], ys[k]]) * 8 + rng.uniform(0, 8, 2)) * world.m_per_px
    angle = rng.uniform(0, 2 * np.pi) if cfg.world.random_rotation else 0.0
    flat, valid = _lookup(offs[inner], centre, angle, world.m_per_px, h, w)
    frac = (np.take(world.mapped.ravel(), flat) & valid).mean()
    if frac < cfg.world.min_mapped_frac:
      continue
    flat, valid = _lookup(offs, centre, angle, world.m_per_px, h, w)
    mapped = np.take(world.mapped.ravel(), flat) & valid
    rgb = np.take(world.rgb.reshape(-1, 3), flat, axis=0)
    rgb[~mapped] = np.asarray(cfg.world.outside_rgb, np.uint8)
    value = np.where(mapped, np.take(world.value.ravel(), flat), 0).astype(
        np.float32)
    depth = None
    if world.depth is not None:
      depth = np.where(valid, np.take(world.depth.ravel(), flat), np.nan)
      depth = depth.astype(np.float32)
    levels = build_pyramid(rgb, pyramid_depth(cfg, res))
    return Window(rgb, mapped, value, res, margin_px, area_px, name,
                  centre, float(angle), depth, levels)
  return None


def _lookup(offs, centre, angle, m_per_px, h, w):
  """Flat map pixel indices for a grid of window offsets (nearest neighbour).

  offs: 1-D offsets (metres) along window x and y from the window centre.
  Returns flat indices into an (h, w) map (len(offs) x len(offs), clipped
  onto the map) and a mask of the points that are really on it. float32 is
  plenty: pixel coordinates stay below 1e5.
  """
  o = (np.asarray(offs) / m_per_px).astype(np.float32)
  c, s = np.float32(np.cos(angle)), np.float32(np.sin(angle))
  cx, cy = np.float32(centre[0] / m_per_px), np.float32(centre[1] / m_per_px)
  # Window x runs along columns (axis 1), window y along rows (axis 0).
  cols = np.floor((cx + c * o)[None, :] - (s * o)[:, None]).astype(np.int64)
  rows = np.floor((cy + s * o)[None, :] + (c * o)[:, None]).astype(np.int64)
  valid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
  return np.clip(rows, 0, h - 1) * w + np.clip(cols, 0, w - 1), valid
