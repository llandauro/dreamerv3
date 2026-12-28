"""Maps as the Seatizen pipeline writes them (env plan §12.2 B, C, J):
own resolution (1.5 cm/px), depth.png, rgb.jpg."""

import numpy as np
import pytest

from boatsim.camera import Camera
from boatsim.config import Config
from boatsim.coverage import Coverage, block_mean
from boatsim.env import BoatEnv
from boatsim.maps import try_window
from boatsim.reward import Reward
from boatsim.dynamics import State
from boatsim.sources import make_source
from boatsim.tests.conftest import make_cfg
from boatsim.tests.test_env import _random_window
from boatsim.world import WorldMap

OUT = Config(preview_px=256, preview_jpeg_quality=85, preview_value_opacity=0.5,
             preview_unmapped_grey=20, rgb_format='jpg', rgb_jpeg_quality=90)


def _world(n, res, seed=0, depth=True):
  rng = np.random.default_rng(seed)
  # Smooth-ish image so JPEG error stays small.
  coarse = rng.integers(0, 256, (n // 16 + 1, n // 16 + 1, 3), dtype=np.uint8)
  rgb = np.kron(coarse, np.ones((16, 16, 1), np.uint8))[:n, :n]
  mapped = np.ones((n, n), bool)
  mapped[:, : n // 5] = False
  value = (rng.uniform(0, 1, (n, n)) > 0.5).astype(np.float32)
  d = None
  if depth:
    d = np.linspace(0.4, 3.0, n * n, dtype=np.float32).reshape(n, n)
    d[: n // 10] = np.nan                     # unknown strip
  return WorldMap.from_arrays(rgb, res, mapped, value, {'site': 'test'}, d)


def _folder_cfg(root, **over):
  return make_cfg(maps__source='folder',
                  maps__folder={'root': str(root), 'value_file': 'value.png',
                                'splits': {'train': ['*'], 'eval': []}},
                  **over)


# ---------------------------------------------------------------- C, J: files

def test_depth_and_jpg_round_trip(tmp_path):
  world = _world(400, 0.05)
  world.save(tmp_path / 'm', OUT)
  files = {p.name for p in (tmp_path / 'm').iterdir()}
  assert {'rgb.jpg', 'depth.png', 'mask.png', 'value.png', 'meta.yaml'} <= files
  assert 'rgb.png' not in files
  back = WorldMap.load(tmp_path / 'm')
  known = np.isfinite(world.depth)
  np.testing.assert_array_equal(np.isfinite(back.depth), known)
  assert np.abs(back.depth[known] - world.depth[known]).max() <= 0.0005 + 1e-6
  # Hard-edged random blocks are a worst case for JPEG; real maps do better.
  assert np.abs(back.rgb.astype(int) - world.rgb).mean() < 8   # JPEG q90
  assert back.meta['depth_median_m'] == pytest.approx(
      np.median(world.depth[known]), abs=1e-3)
  # Saving again as png replaces the jpg; saving without depth removes it.
  WorldMap(world.rgb, world.mapped, world.value, 0.05, {}).save(
      tmp_path / 'm', Config(OUT, rgb_format='png'))
  files = {p.name for p in (tmp_path / 'm').iterdir()}
  assert 'rgb.png' in files and 'rgb.jpg' not in files
  assert 'depth.png' not in files
  assert WorldMap.load(tmp_path / 'm').depth is None


def test_folder_source_reads_jpg_and_depth(tmp_path):
  _world(1600, 0.015).save(tmp_path / 'a', OUT)
  _world(1600, 0.015, seed=1, depth=False).save(tmp_path / 'b', OUT)
  cfg = _folder_cfg(tmp_path)
  src = make_source(cfg, 'train')
  assert src.names() == ['a', 'b']
  a, b = src.load_map('a'), src.load_map('b')
  assert a.m_per_px == 0.015            # keep: own resolution, not resampled
  assert a.depth is not None and b.depth is None


# ---------------------------------------------------------------- B: resolution

def test_env_runs_on_fine_map_with_depth(tmp_path):
  _world(2400, 0.015).save(tmp_path / 'a', OUT)
  env = BoatEnv(_folder_cfg(tmp_path), seed=0)
  obs = env.reset()
  assert env.window.res == 0.015
  assert env.window.depth is not None
  assert len(env.window.levels) == 3      # 6.25 cm spacing / 1.5 cm -> level 2
  assert obs['image'].shape == (64, 64, 3)
  for _ in range(30):
    obs, _, done, _ = env.step(np.array([1.0, 0.3]))
    assert obs['log']['camera_upsampled'] == 0
    if done:
      env.reset()
  assert env.render().shape[:2] == (512, 512)


def test_camera_averages_finer_raster(cfg):
  # Raster 4x finer than the camera: each image pixel is the mean of 4x4.
  res = cfg.derived.camera_m_per_px / 4
  win = _random_window(cfg, res=res)
  cam = Camera(cfg)
  n = cfg.camera.size_px
  col0, row0 = 1600, 1520                  # multiples of 4: blocks line up
  x, y = col0 * res - win.margin_m, row0 * res - win.margin_m
  img = cam.observe(win, x, y, -np.pi / 2)
  assert not cam.last_upsampled
  block = win.rgb[row0 - 2 * n:row0 + 2 * n, col0 - 2 * n:col0 + 2 * n]
  block = block.reshape(n, 4, n, 4, 3).astype(float).mean((1, 3))
  assert np.abs(img - block).max() <= 1.0  # integer rounding per level


def test_camera_upsamples_coarser_raster(cfg):
  res = cfg.derived.camera_m_per_px * 2
  win = _random_window(cfg, res=res)
  cam = Camera(cfg)
  col0, row0 = 100, 90
  x, y = col0 * res - win.margin_m, row0 * res - win.margin_m
  img = cam.observe(win, x, y, -np.pi / 2)
  assert cam.last_upsampled
  np.testing.assert_array_equal(img[0::2, 0::2], img[1::2, 1::2])


@pytest.mark.parametrize('res', [0.015, 0.0625 / 4, 0.0625, 0.1])
def test_coverage_values_at_any_resolution(cfg, res):
  win = _random_window(cfg, res=res)
  win.value[:] = 1.0
  cov = Coverage(cfg)
  cov.reset(win)
  assert cov.cell_value == pytest.approx(1.0)
  f = cfg.camera.footprint_m
  _, value = cov.update(cfg.world.area_m / 2, cfg.world.area_m / 2, 0.0, f)
  _, terms = Reward(cfg)(value, State(0, 0, 0, 0, 0), False, False, False)
  assert terms['area'] == pytest.approx(cfg.reward.area_weight * f * f)


def test_block_mean_is_pixel_mean_when_whole(cfg):
  win = _random_window(cfg)               # raster at the camera spacing
  k = round(cfg.coverage.cell_m / win.res)
  n = cfg.derived.grid_cells
  expected = win.inner(win.value).reshape(n, k, n, k).mean((1, 3))
  np.testing.assert_allclose(block_mean(win, win.value, n, cfg.coverage.cell_m),
                             expected, rtol=1e-6)


def test_try_window_is_public_for_the_pipeline():
  cfg = make_cfg()
  world = _world(2000, 0.015)
  win = try_window(cfg, world, 'tile', np.random.default_rng(0))
  assert win is not None and win.inner(win.mapped).mean() >= 0.5


# ---------------------------------------------------------------- procedural

def test_procedural_depth_in_range(cfg):
  world = make_source(cfg, 'train').load_map('procedural_train_0000')
  lo, hi = cfg.maps.procedural.depth_range_m
  assert world.depth is not None
  assert lo - 1e-6 <= np.nanmin(world.depth) and np.nanmax(world.depth) <= hi + 1e-6
  assert np.nanmax(world.depth) - np.nanmin(world.depth) > 0.3 * (hi - lo)


def test_procedural_own_resolution():
  cfg = make_cfg(maps__procedural__m_per_px=0.03, maps__procedural__size_m=30.0)
  env = BoatEnv(cfg, seed=0)
  env.reset()
  assert env.window.res == 0.03
  env.step(np.array([1.0, 0.0]))
