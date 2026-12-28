"""Map sources: where the simulator's seafloor maps come from.

The simulator never reads a dataset directly. It asks a MapSource for map
names per split and loads WorldMap objects by name. Anything that can produce
the four things below can feed the simulator:

  rgb       (H, W, 3) uint8   top-down seafloor image, north up
  mapped    (H, W) bool       True where real seafloor was imaged (optional)
  value     (H, W) float 0-1  hidden "coral" value per pixel (optional)
  m_per_px  float             metres per pixel

Choose the source in env.yaml -> maps.source:
  procedural    placeholder maps generated in memory (no data needed; settings
                in boatsim/tests/procedural.yaml, merged by the tests)
  folder        processed map folders on disk, from any data pipeline
  module:Class  your own subclass of MapSource (see template.py)

make_source() also applies the dataset-independent rules from env.yaml:
a missing value layer (maps.missing_value) and a resolution that differs from
the camera's (maps.resolution_mismatch; default keep: the map keeps its own
m_per_px and the camera resamples it, env plan §12.2 B).

Optional fifth layer: depth (H, W) float metres, NaN = unknown (env plan
§12.2 C).
"""

import importlib

import numpy as np
from PIL import Image

from boatsim.world import WorldMap


class MapSource:
  """Base class. Subclasses implement names() and load_map().

  Constructed as Source(options, split, m_per_px, cfg):
    options   the source's own block of env.yaml (maps.<source>, or
              maps.custom for a module:Class source)
    split     'train' or 'eval'
    m_per_px  the camera's sample spacing (camera.footprint_m /
              camera.size_px). With maps.resolution_mismatch: keep (default)
              maps may have any resolution; the camera averages finer maps
              and upsamples coarser ones. error / resample need this one.
    cfg       the whole config, read-only, for anything else
  """

  def __init__(self, options, split, m_per_px, cfg):
    self.options = options
    self.split = split
    self.m_per_px = m_per_px
    self.cfg = cfg

  def names(self):
    """List of map names in this split. Must be non-empty and stable."""
    raise NotImplementedError

  def load_map(self, name):
    """Return the WorldMap called name (use WorldMap.from_arrays)."""
    raise NotImplementedError


_REGISTRY = {}


def register(name):
  def decorator(cls):
    _REGISTRY[name] = cls
    return cls
  return decorator


def source_class(name):
  if ':' in name:
    module, attr = name.split(':', 1)
    cls = getattr(importlib.import_module(module), attr)
  else:
    # Import the built-in sources so they register themselves.
    from boatsim.sources import folder, procedural  # noqa: F401
    if name not in _REGISTRY:
      raise ValueError(
          f'maps.source {name!r} is not a built-in source '
          f'({sorted(_REGISTRY)}) or a module:Class path')
    cls = _REGISTRY[name]
  if not (isinstance(cls, type) and issubclass(cls, MapSource)):
    raise TypeError(f'maps.source {name!r} is not a MapSource subclass')
  return cls


class CheckedSource:
  """Wraps a MapSource; makes every map it returns usable by the simulator."""

  def __init__(self, source, maps_cfg, m_per_px):
    self.source = source
    self.maps_cfg = maps_cfg
    self.m_per_px = m_per_px
    self._names = list(source.names())
    if not self._names:
      raise ValueError(
          f'map source {maps_cfg.source!r} has no maps for split '
          f'{source.split!r} (check maps.{maps_cfg.source} in env.yaml)')

  def names(self):
    return self._names

  def load_map(self, name):
    world = self.source.load_map(name)
    if not isinstance(world, WorldMap):
      raise TypeError(f'{type(self.source).__name__}.load_map must return a '
                      f'WorldMap, got {type(world).__name__}')
    world = _fit_resolution(world, self.m_per_px, self.maps_cfg, name)
    if world.value is None:
      method = self.maps_cfg.missing_value
      if method == 'error':
        raise ValueError(f'map {name!r} has no value layer '
                         '(maps.missing_value: error)')
      world.value = (world.mapped.astype(np.float32) if method == 'uniform'
                     else np.zeros(world.mapped.shape, np.float32))
      world.meta['value_filled'] = method
    world.value = np.where(world.mapped, world.value, 0).astype(np.float32)
    if world.depth is not None:
      world.depth = np.where(world.depth > 0, world.depth,
                             np.nan).astype(np.float32)
    world.meta.setdefault('name', name)
    return world


def _fit_resolution(world, m_per_px, maps_cfg, name):
  if maps_cfg.resolution_mismatch == 'keep':
    return world
  rel = abs(world.m_per_px - m_per_px) / m_per_px
  if rel <= maps_cfg.resolution_tolerance:
    return world
  if maps_cfg.resolution_mismatch == 'error':
    raise ValueError(
        f'map {name!r} has m_per_px {world.m_per_px:.5g} but the camera needs '
        f'{m_per_px:.5g} (camera.footprint_m / camera.size_px). Rebuild the '
        'maps for this camera, or set maps.resolution_mismatch: keep or '
        'resample')
  scale = world.m_per_px / m_per_px
  h, w = world.mapped.shape
  size = (max(1, round(w * scale)), max(1, round(h * scale)))
  rgb = np.array(Image.fromarray(world.rgb).resize(size, Image.BILINEAR))
  mapped = np.array(Image.fromarray(
      world.mapped.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
  value = None
  if world.value is not None:
    value = np.array(Image.fromarray(world.value.astype(np.float32)).resize(
        size, Image.BILINEAR)).clip(0, 1)
  depth = None
  if world.depth is not None:   # nearest, so unknown (NaN) does not spread
    depth = np.array(Image.fromarray(world.depth.astype(np.float32)).resize(
        size, Image.NEAREST))
  meta = dict(world.meta, resampled_from_m_per_px=world.m_per_px)
  return WorldMap(rgb, mapped, value, m_per_px, meta, depth)


def make_source(cfg, split):
  """The configured map source for a split, with the env.yaml rules applied."""
  name = cfg.maps.source
  cls = source_class(name)
  options = cfg.maps.custom if ':' in name else cfg.maps.get(name)
  if options is None:
    hint = (' Its settings are in boatsim/tests/procedural.yaml: load_config('
            "merge=['boatsim/tests/procedural.yaml'])" if name == 'procedural' else '')
    raise ValueError(f'maps.source is {name!r} but env.yaml has no maps.{name} '
                     f'block.{hint}')
  m_per_px = cfg.derived.camera_m_per_px
  source = cls(options, split, m_per_px, cfg)
  return CheckedSource(source, cfg.maps, m_per_px)
