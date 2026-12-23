"""Map sources: the simulator must work with maps from any dataset."""

import numpy as np
import pytest
import yaml
from PIL import Image

from boatsim.env import BoatEnv
from boatsim.sources import MapSource, make_source
from boatsim.tests.conftest import make_cfg
from boatsim.world import WorldMap


class FlatSource(MapSource):
  """A custom source as a new dataset would write it (see template.py)."""

  def names(self):
    return [f'flat_{i}' for i in range(self.options.count)]

  def load_map(self, name):
    n = int(self.options.size_m / self.m_per_px)
    rng = np.random.default_rng(int(name.split('_')[1]))
    rgb = rng.integers(0, 256, (n, n, 3), dtype=np.uint8)
    return WorldMap.from_arrays(rgb, self.m_per_px)  # no mask, no value


def _write_folder_map(folder, n, m_per_px, value=True):
  folder.mkdir(parents=True)
  rng = np.random.default_rng(0)
  Image.fromarray(rng.integers(0, 256, (n, n, 3), dtype=np.uint8)).save(
      folder / 'rgb.png')
  mask = np.full((n, n), 255, np.uint8)
  mask[:, : n // 4] = 0
  Image.fromarray(mask).save(folder / 'mask.png')
  if value:
    Image.fromarray(np.full((n, n), 128, np.uint8)).save(folder / 'value.png')
  with open(folder / 'meta.yaml', 'w') as f:
    yaml.safe_dump({'m_per_px': m_per_px}, f)


def test_custom_module_source_runs_env():
  cfg = make_cfg(maps__source='boatsim.tests.test_sources:FlatSource',
                 maps__custom={'count': 2, 'size_m': 50.0})
  env = BoatEnv(cfg, seed=0)
  env.reset()
  # No value layer given -> maps.missing_value: uniform -> every mapped px = 1.
  assert env.coverage.total_value == pytest.approx(env.coverage.cell_value.size,
                                                   rel=0.5)
  for _ in range(20):
    if env.step(np.array([1.0, 0.2]))[2]:
      env.reset()


def test_folder_source(tmp_path):
  res = 0.0625
  _write_folder_map(tmp_path / 'site_a', 800, res)
  _write_folder_map(tmp_path / 'site_b', 800, res, value=False)
  cfg = make_cfg(maps__source='folder',
                 maps__folder={'root': str(tmp_path), 'value_file': 'value.png',
                               'splits': {'train': ['site_*'], 'eval': []}})
  src = make_source(cfg, 'train')
  assert src.names() == ['site_a', 'site_b']
  a, b = src.load_map('site_a'), src.load_map('site_b')
  assert a.value[a.mapped].mean() == pytest.approx(128 / 255)
  assert (a.value[~a.mapped] == 0).all()
  assert b.meta['value_filled'] == 'uniform'
  env = BoatEnv(cfg, seed=0)
  env.reset()
  env.step(np.array([1.0, 0.0]))
  with pytest.raises(ValueError, match='no maps'):
    make_source(cfg, 'eval')


def test_resolution_mismatch(tmp_path):
  _write_folder_map(tmp_path / 'coarse', 400, 0.125)
  folder = {'root': str(tmp_path), 'value_file': 'value.png',
            'splits': {'train': ['coarse'], 'eval': []}}
  cfg = make_cfg(maps__source='folder', maps__folder=folder,
                 maps__resolution_mismatch='error')
  with pytest.raises(ValueError, match='m_per_px'):
    make_source(cfg, 'train').load_map('coarse')
  cfg = make_cfg(maps__source='folder', maps__folder=folder,
                 maps__resolution_mismatch='resample')
  world = make_source(cfg, 'train').load_map('coarse')
  assert world.m_per_px == cfg.derived.camera_m_per_px
  assert world.rgb.shape[:2] == (800, 800)


def test_missing_value_error():
  cfg = make_cfg(maps__source='boatsim.tests.test_sources:FlatSource',
                 maps__custom={'count': 1, 'size_m': 50.0},
                 maps__missing_value='error')
  with pytest.raises(ValueError, match='no value layer'):
    make_source(cfg, 'train').load_map('flat_0')


def test_bad_source_name():
  cfg = make_cfg()
  cfg.maps.source = 'nope'
  with pytest.raises(ValueError, match='not a built-in source'):
    make_source(cfg, 'train')
