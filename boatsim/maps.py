"""Map library and survey windows.

At each reset the library picks a map from the split, then a square survey
window of world.area_m at a random position and (optionally) angle, with at
least world.min_mapped_frac mapped seafloor. The window is resampled once into
a window-aligned raster at the camera resolution, so the rest of the episode
reads plain arrays.

Window frame (used by every other module): metres, x to the right, y down,
origin at the top-left corner of the survey area. The area is
[0, area_m] x [0, area_m]. The raster extends margin_px pixels beyond the
area on every side, so raster pixel (r, c) has its centre at
((c + 0.5) * res - margin_m, (r + 0.5) * res - margin_m).
"""

import collections
import dataclasses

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
    cfg, d = self.cfg, self.cfg.derived
    res = d.camera_m_per_px
    area_m = cfg.world.area_m
    n = d.window_px
    # Window raster pixel centres, relative to the window centre (metres).
    offs = (np.arange(n) + 0.5) * res - d.margin_px * res - area_m / 2
    # A coarse grid over the survey area only, for the quick mapped check.
    step = max(1, d.area_px // 64)
    inner = slice(d.margin_px, d.margin_px + d.area_px, step)
    h, w = world.mapped.shape
    # Candidate centres: random mapped pixels (works for sparse masks too).
    ys, xs = np.nonzero(world.mapped[::8, ::8])
    if not len(ys):
      return None
    for _ in range(cfg.world.window_tries):
      k = rng.integers(len(ys))
      centre = (np.array([xs[k], ys[k]]) * 8 + rng.uniform(0, 8, 2)) * world.m_per_px
      angle = rng.uniform(0, 2 * np.pi) if cfg.world.random_rotation else 0.0
      cols, rows, valid = _lookup(offs[inner], centre, angle, world.m_per_px,
                                  h, w)
      frac = (world.mapped[rows, cols] & valid).mean()
      if frac < cfg.world.min_mapped_frac:
        continue
      cols, rows, valid = _lookup(offs, centre, angle, world.m_per_px, h, w)
      mapped = world.mapped[rows, cols] & valid
      rgb = world.rgb[rows, cols].copy()
      rgb[~mapped] = np.asarray(cfg.world.outside_rgb, np.uint8)
      value = np.where(mapped, world.value[rows, cols], 0).astype(np.float32)
      return Window(rgb, mapped, value, res, d.margin_px, d.area_px, name,
                    centre, float(angle))
    return None


def _lookup(offs, centre, angle, m_per_px, h, w):
  """Map pixel indices for a grid of window offsets (nearest neighbour).

  offs: 1-D offsets (metres) along window x and y from the window centre.
  Returns cols, rows (len(offs) x len(offs)) and a mask of points on the map.
  """
  dx, dy = np.meshgrid(offs, offs)
  c, s = np.cos(angle), np.sin(angle)
  mx = centre[0] + c * dx - s * dy
  my = centre[1] + s * dx + c * dy
  cols = np.floor(mx / m_per_px).astype(np.int64)
  rows = np.floor(my / m_per_px).astype(np.int64)
  valid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
  return np.clip(cols, 0, w - 1), np.clip(rows, 0, h - 1), valid
