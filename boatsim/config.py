"""Load and check the BoatSim YAML config.

Every number the simulator uses comes from the config. Code reads it as
attribute access (cfg.camera.size_px). Overrides use dotted keys:
load_config(path, overrides={'camera.size_px': 96}).

The simulator needs only env.yaml. data.yaml (map building) is merged in when
given, for tools that need both (e.g. the data pipeline's prepare).

Values computed from other values are never stored in a file: derive(cfg)
computes all of them, and load_config puts the result in cfg.derived.
"""

import copy
import math
import os
import pathlib
import warnings

import yaml

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
DEFAULT_ENV_CONFIG = PACKAGE_DIR / 'configs' / 'env.yaml'
DEFAULT_DATA_CONFIG = PACKAGE_DIR / 'configs' / 'data.yaml'

# Ratios that must be whole numbers are accepted within this tolerance.
_WHOLE_TOL = 1e-6


class Config(dict):
  """A dict whose keys can also be read as attributes, recursively."""

  def __getattr__(self, key):
    try:
      return self[key]
    except KeyError:
      raise AttributeError(f'config has no key {key!r} (keys: {list(self)})')

  def __setattr__(self, key, value):
    self[key] = value

  def __deepcopy__(self, memo):
    return Config({k: copy.deepcopy(v, memo) for k, v in self.items()})


def _wrap(node):
  if isinstance(node, dict):
    return Config({k: _wrap(v) for k, v in node.items()})
  if isinstance(node, list):
    return [_wrap(v) for v in node]
  return node


def plain(node):
  """Config -> plain dicts/lists, e.g. for yaml.safe_dump."""
  if isinstance(node, dict):
    return {str(k): plain(v) for k, v in node.items()}
  if isinstance(node, (list, tuple)):
    return [plain(v) for v in node]
  if hasattr(node, 'item'):  # numpy scalar
    return node.item()
  return node


def resolve_path(path):
  """Expand ~ and make relative paths relative to the repo root."""
  path = pathlib.Path(os.path.expanduser(str(path)))
  return path if path.is_absolute() else (REPO_DIR / path)


def _read(path):
  with open(path) as f:
    return _wrap(yaml.safe_load(f))


def load_config(env_config=None, data_config=None, overrides=None):
  """Load env.yaml (and data.yaml if given), apply overrides, check, derive.

  env_config: path, or None for the repo's env.yaml.
  data_config: path, True for the repo's data.yaml, or None to skip it.
  overrides: {'section.key': value} into the merged config.
  """
  env_path = resolve_path(env_config) if env_config else DEFAULT_ENV_CONFIG
  cfg = _read(env_path)
  sources = {'env': str(env_path)}
  if data_config:
    data_path = (DEFAULT_DATA_CONFIG if data_config is True
                 else resolve_path(data_config))
    data = _read(data_path)
    clash = set(cfg) & set(data)
    if clash:
      raise ValueError(f'keys in both env and data config: {sorted(clash)}')
    cfg = Config({**data, **cfg})
    sources['data'] = str(data_path)
  for key, value in (overrides or {}).items():
    node = cfg
    *parents, leaf = key.split('.')
    for part in parents:
      node = node[part]
    if leaf not in node:
      raise KeyError(f'override {key!r} does not match a config key')
    node[leaf] = _wrap(value)
  check_config(cfg)
  cfg['derived'] = derive(cfg)
  cfg['_sources'] = sources
  return cfg


def _whole(value, what):
  n = round(value)
  if abs(value - n) > _WHOLE_TOL * max(1.0, abs(value)) or n < 1:
    raise ValueError(f'{what} must be a whole number >= 1, got {value:.6g}')
  return int(n)


def derive(cfg):
  """Every value computed from the primary settings (env plan §1b).

  Raises ValueError, naming the keys, when a ratio that must be whole is not.
  """
  cam, world, cov = cfg.camera, cfg.world, cfg.coverage
  m_per_px = cam.footprint_m / cam.size_px
  obs_px_m = world.area_m / cov.obs_size_px
  d = Config()
  d.camera_m_per_px = m_per_px
  d.coverage_px_m = obs_px_m
  d.grid_cells = _whole(world.area_m / cov.cell_m,
                        'world.area_m / coverage.cell_m')
  d.cells_per_obs_px = _whole(
      obs_px_m / cov.cell_m,
      '(world.area_m / coverage.obs_size_px) / coverage.cell_m')
  d.map_px_per_cell = _whole(
      cov.cell_m / m_per_px,
      'coverage.cell_m / (camera.footprint_m / camera.size_px)')
  footprint_cells = _whole(cam.footprint_m / cov.cell_m,
                           'camera.footprint_m / coverage.cell_m')
  d.cells_per_footprint = footprint_cells ** 2
  d.area_px = _whole(world.area_m / m_per_px,
                     'world.area_m / (camera.footprint_m / camera.size_px)')
  # Window raster margin: the fence plus half the footprint diagonal, so the
  # camera never reads past the raster even at the fence.
  margin_m = world.hard_boundary_m + cam.footprint_m * math.sqrt(2) / 2
  d.margin_px = int(math.ceil(margin_m / m_per_px)) + 1
  d.window_px = d.area_px + 2 * d.margin_px
  # Area seeable on one battery at full speed, as a fraction of the window.
  full_drain = cfg.battery.idle_drain + cfg.battery.speed_drain
  steps = (min(1.0 / full_drain, cfg.episode.max_steps) if full_drain > 0
           else cfg.episode.max_steps)
  seeable = cfg.dynamics.max_speed * cfg.dynamics.dt_s * steps * cam.footprint_m
  d.budget_area_frac = seeable / world.area_m ** 2
  lo, hi = cfg.battery.budget_warn_range
  if not lo <= d.budget_area_frac <= hi:
    warnings.warn(
        f'one battery can see {d.budget_area_frac:.0%} of the window, outside '
        f'battery.budget_warn_range {lo:.0%}-{hi:.0%} (battery.*, '
        'dynamics.max_speed, camera.footprint_m, world.area_m)')
  return d


def check_config(cfg):
  """Fail early on settings that cannot work together."""
  if cfg.coverage.obs_size_px != cfg.camera.size_px:
    # DreamerV3 stacks all image observations along channels (rssm.py), so
    # they must share height and width.
    raise ValueError('coverage.obs_size_px must equal camera.size_px')
  if cfg.dynamics.max_speed <= cfg.dynamics.min_speed:
    raise ValueError('dynamics.max_speed must exceed dynamics.min_speed')
  if cfg.dynamics.min_speed < 0:
    raise ValueError('dynamics.min_speed must be >= 0 (no reverse)')
  if cfg.camera.footprint_m >= cfg.world.area_m:
    raise ValueError('camera.footprint_m must be smaller than world.area_m')
  for key in ('dt_s', 'tau_speed_s', 'tau_brake_s', 'tau_turn_s'):
    if cfg.dynamics[key] <= 0:
      raise ValueError(f'dynamics.{key} must be positive')
  if cfg.world.boundary_mode not in ('terminate', 'clamp'):
    raise ValueError("world.boundary_mode must be 'terminate' or 'clamp'")
  if 2 * cfg.world.start_margin_m >= cfg.world.area_m:
    raise ValueError('world.start_margin_m leaves no room to start')
  if cfg.maps.missing_value not in ('uniform', 'zero', 'error'):
    raise ValueError("maps.missing_value must be 'uniform', 'zero' or 'error'")
  if cfg.maps.resolution_mismatch not in ('error', 'resample'):
    raise ValueError("maps.resolution_mismatch must be 'error' or 'resample'")
