"""Procedural source: placeholder seafloor maps generated in memory.

Lets the simulator run and train before any dataset is processed. Each map is
a textured sand background with clustered blobs of a few classes (live coral,
dead coral, algae by default); the value layer is exact, from each class's
value. Each map also gets a smooth depth field in depth_range_m (env plan
§12.2 C), drawn from its own random stream so the images do not change with
it. All settings are in boatsim/tests/procedural.yaml -> maps.procedural
(merged over env.yaml by load_config(merge=...)); m_per_px null = the
camera's sample spacing.

Map i of the train split uses seed `seed + i`; eval maps start at
`seed + eval_seed_offset`, so the two never share a map.
"""

import numpy as np
from PIL import Image

from boatsim.sources import MapSource, register
from boatsim.world import WorldMap


@register('procedural')
class ProceduralSource(MapSource):

  def __init__(self, options, split, m_per_px, cfg):
    super().__init__(options, split, m_per_px, cfg)
    if options.size_m <= cfg.world.area_m:
      raise ValueError('maps.procedural.size_m must exceed world.area_m')
    self.count = int(options.maps[split])
    offset = options.seed + (options.eval_seed_offset if split == 'eval' else 0)
    self.seeds = [offset + i for i in range(self.count)]
    # Own resolution if set (env plan §12.2 B), else the camera's spacing.
    self.map_m_per_px = options.get('m_per_px') or m_per_px

  def names(self):
    return [f'procedural_{self.split}_{i:04d}' for i in range(self.count)]

  def load_map(self, name):
    index = int(name.rsplit('_', 1)[1])
    seed = self.seeds[index]
    res = self.map_m_per_px
    rgb, mapped, value = generate(self.options, res, seed)
    depth = None
    if self.options.get('depth_range_m'):
      depth = generate_depth(self.options, res, seed, mapped.shape)
    return WorldMap.from_arrays(
        rgb, res, mapped, value,
        {'source': 'procedural', 'seed': seed, 'split': self.split},
        depth=depth)


def _noise(rng, shape, cell_px):
  """Smooth random field in about [-1, 1] with features of about cell_px."""
  h, w = shape
  gh, gw = int(np.ceil(h / cell_px)) + 3, int(np.ceil(w / cell_px)) + 3
  coarse = rng.standard_normal((gh, gw)).astype(np.float32)
  # Bilinear upsampling (PIL is ~10x faster than ndimage.zoom at 1.5 cm/px).
  fine = np.asarray(Image.fromarray(coarse, 'F').resize(
      (gw * cell_px, gh * cell_px), Image.BILINEAR))
  fine = fine[cell_px:cell_px + h, cell_px:cell_px + w]
  return fine / (np.abs(fine).max() + 1e-6)


def _blob_mask(rng, radius_px, size):
  """Irregular disc of mean radius radius_px inside a size x size box."""
  yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
  ang = np.arctan2(yy, xx)
  wobble = np.zeros_like(ang)
  for k in (2, 3, 5):
    wobble += rng.uniform(0, 0.12) * np.sin(k * ang + rng.uniform(0, 2 * np.pi))
  return np.hypot(yy, xx) <= radius_px * (1 + wobble)


def generate(o, m_per_px, seed):
  """Returns rgb (H, W, 3) uint8, mapped (H, W) bool, value (H, W) float32."""
  rng = np.random.default_rng(seed)
  n = int(round(o.size_m / m_per_px))
  shape = (n, n)

  # Sum of unit-std noise fields, scaled so the total has std texture_strength.
  texture = np.zeros(shape, np.float32)
  for scale_m in o.texture_scales_m:
    field = _noise(rng, shape, max(1, int(round(scale_m / m_per_px))))
    texture += field / (field.std() + 1e-6)
  texture *= o.texture_strength / np.sqrt(max(1, len(o.texture_scales_m)))

  rgb = np.broadcast_to(np.asarray(o.sand_rgb, np.float32), (n, n, 3)).copy()
  value = np.zeros(shape, np.float32)

  names = list(o.classes)
  shares = np.array([o.classes[k].share for k in names], np.float64)
  shares /= shares.sum()
  area_m2 = o.size_m ** 2
  clusters = rng.poisson(o.clusters_per_100m2 * area_m2 / 100)
  lo, hi = o.blobs_per_cluster
  r_lo, r_hi = o.blob_radius_m
  for _ in range(clusters):
    centre = rng.uniform(0, o.size_m, 2)
    for _ in range(rng.integers(lo, hi + 1)):
      cls = o.classes[names[rng.choice(len(names), p=shares)]]
      pos = centre + rng.normal(0, o.cluster_spread_m, 2)
      r_px = rng.uniform(r_lo, r_hi) / m_per_px
      size = int(np.ceil(2.6 * r_px)) | 1
      mask = _blob_mask(rng, r_px, size)
      cx, cy = (pos / m_per_px).astype(int) - size // 2
      # Clip the blob box to the map.
      x0, y0 = max(cx, 0), max(cy, 0)
      x1, y1 = min(cx + size, n), min(cy + size, n)
      if x0 >= x1 or y0 >= y1:
        continue
      m = mask[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
      colour = np.asarray(cls.rgb, np.float32) + rng.uniform(
          -o.color_jitter, o.color_jitter, 3)
      rgb[y0:y1, x0:x1][m] = colour
      value[y0:y1, x0:x1][m] = cls.value

  rgb *= (1 + texture)[..., None]
  tint = np.asarray(o.water_tint_rgb, np.float32)
  rgb = rgb * (1 - o.water_tint) + tint * o.water_tint

  mapped = np.ones(shape, bool)
  h_lo, h_hi = o.hole_radius_m
  yy, xx = np.ogrid[:n, :n]
  for _ in range(int(o.unmapped_holes)):
    c = rng.uniform(0, n, 2)
    r = rng.uniform(h_lo, h_hi) / m_per_px
    mapped &= (yy - c[1]) ** 2 + (xx - c[0]) ** 2 > r ** 2

  return np.clip(rgb, 0, 255).astype(np.uint8), mapped, value


def generate_depth(o, m_per_px, seed, shape):
  """Smooth depth field (metres) spanning about o.depth_range_m."""
  rng = np.random.default_rng([seed, 1])   # separate stream from generate()
  lo, hi = o.depth_range_m
  cell_px = max(1, int(round(o.depth_scale_m / m_per_px)))
  field = _noise(rng, shape, cell_px)      # about [-1, 1]
  return (lo + (hi - lo) * (field + 1) / 2).astype(np.float32)
