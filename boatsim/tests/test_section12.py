"""Env plan §12.3: footprint from depth (A), coverage and reward per m^2 (D),
placeholder maps (I) and the experiment splits file (L)."""

import time

import numpy as np
import pytest
import yaml

from boatsim import splits
from boatsim.camera import Camera
from boatsim.config import Config, load_config
from boatsim.coverage import Coverage
from boatsim.env import BoatEnv
from boatsim.sources import make_source
from boatsim.tests.conftest import DEPTH, PROCEDURAL, make_cfg
from boatsim.tests.test_env import _random_window
from boatsim.world import WorldMap

OUT = Config(preview_px=128, preview_jpeg_quality=85, preview_value_opacity=0.5,
             preview_unmapped_grey=20, rgb_format='jpg', rgb_jpeg_quality=90)


def depth_cfg(**over):
  return make_cfg(**{k.replace('.', '__'): v for k, v in DEPTH.items()}, **over)


def _flat_window(cfg, depth, res=0.015):
  win = _random_window(cfg, res=res)
  win.depth = np.full(win.mapped.shape, depth, np.float32)
  return win


# ---------------------------------------------------------------- A: footprint

def test_footprint_follows_depth_and_clips():
  cfg = depth_cfg()
  cam = Camera(cfg)
  k = cfg.camera.footprint_per_height
  lo, hi = cfg.camera.footprint_range_m
  assert cam.reset(_flat_window(cfg, 1.2)) == pytest.approx(k * 1.2)
  assert cam.reset(_flat_window(cfg, 0.05)) == pytest.approx(lo)
  assert cam.reset(_flat_window(cfg, 40.0)) == pytest.approx(hi)


def test_unknown_depth_keeps_last_footprint():
  cfg = depth_cfg()
  cam = Camera(cfg)
  win = _flat_window(cfg, 2.0)
  a = cfg.world.area_m
  win.depth[:, : win.depth.shape[1] // 2] = np.nan   # left half unknown
  cam.reset(win)
  f = cam.follow_depth(win, 0.75 * a, a / 2)        # known: 0.86 * 2
  assert f == pytest.approx(cfg.camera.footprint_per_height * 2.0)
  assert cam.follow_depth(win, 0.1 * a, a / 2) == f  # unknown: unchanged
  assert cam.follow_depth(win, -100.0, -100.0) == f  # off the raster


def test_no_depth_layer_uses_footprint_m():
  cfg = depth_cfg()
  cam = Camera(cfg)
  win = _random_window(cfg, res=0.015)
  assert win.depth is None
  assert cam.reset(win) == cfg.camera.footprint_m
  assert cam.follow_depth(win, 5.0, 5.0) == cfg.camera.footprint_m


def test_fixed_mode_ignores_depth(cfg):
  cam = Camera(cfg)
  assert cfg.camera.footprint_mode == 'fixed'
  assert cam.reset(_flat_window(cfg, 2.0, res=0.0625)) == cfg.camera.footprint_m


def test_camera_at_depth_averages_and_upsamples():
  cfg = depth_cfg()
  cam = Camera(cfg)
  win = _flat_window(cfg, 1.0, res=0.015)
  # Deep: 3.44 m footprint -> 5.4 cm spacing over 1.5 cm pixels: averaged.
  cam.footprint = cam.footprint_for_depth(4.0)
  img = cam.observe(win, 10.0, 10.0, 0.3)
  assert not cam.last_upsampled and img.std() < 50   # random pixels, averaged
  # Shallow: 0.3 m footprint -> 0.47 cm spacing: upsampled.
  cam.footprint = cam.footprint_for_depth(0.1)
  cam.observe(win, 10.0, 10.0, 0.3)
  assert cam.last_upsampled


def test_crop_scales_with_footprint():
  """Image pixel (r, c) lies footprint * offset away from the boat."""
  cfg = depth_cfg()
  cam = Camera(cfg)
  n = cfg.camera.size_px
  for f in (0.5, 2.0):
    pts = cam.footprint_points(10.0, 10.0, 0.0, f)
    span = pts[0, -1, 1] - pts[0, 0, 1]     # across-track, row 0
    assert span == pytest.approx(f * (n - 1) / n)


# ---------------------------------------------------------------- D: coverage

@pytest.mark.parametrize('footprint', [0.3, 0.86, 1.7, 4.0])
def test_reward_per_m2_whatever_the_footprint(footprint):
  """1 m^2 of new all-coral pays area_weight at any footprint. One step
  counts whole cells (a 0.3 m footprint can be ~30 % off on its own); over
  random poses the mean matches footprint^2."""
  cfg = depth_cfg()
  win = _random_window(cfg, res=0.015)
  win.value[:] = 1.0
  rng = np.random.default_rng(0)
  paid = []
  cov = Coverage(cfg)
  cov.reset(win)
  for _ in range(200):
    cov.seen[:] = False
    x, y = rng.uniform(5, 15, 2)
    _, value = cov.update(x, y, rng.uniform(-np.pi, np.pi), footprint)
    paid.append(cfg.reward.area_weight * value * cfg.coverage.cell_m ** 2)
  assert np.mean(paid) == pytest.approx(cfg.reward.area_weight * footprint ** 2,
                                        rel=0.05)


def test_coverage_bounded_and_standing_still():
  cfg = depth_cfg(dynamics__current_max=0.0, dynamics__current_noise=0.0)
  env = BoatEnv(cfg, seed=3)
  env.reset()
  first = None
  for i in range(8):
    _, _, done, info = env.step(np.array([-1.0, 0.0]))
    if i >= 2:   # after the lag the boat has stopped
      first = info['reward_terms']['area'] if first is None else first
      assert info['reward_terms']['area'] == 0.0
  assert env.coverage.seen_frac <= 1.0
  assert env.coverage.seen_count * cfg.coverage.cell_m ** 2 <= cfg.world.area_m ** 2


def test_depth_mode_env_runs_and_logs_footprint():
  cfg = depth_cfg(maps__procedural__m_per_px=0.03, maps__procedural__size_m=40.0)
  env = BoatEnv(cfg, seed=0)
  obs = env.reset()
  lo, hi = cfg.camera.footprint_range_m
  feet = []
  for _ in range(60):
    obs, _, done, info = env.step(np.array([1.0, 0.1]))
    feet.append(obs['log']['footprint_m'])
    assert lo <= info['footprint_m'] <= hi
    if done:
      env.reset()
  assert np.std(feet) > 0     # the footprint changes along the path


def test_speed_depth_mode():
  """> 1000 steps/s on one core in depth mode (env plan §12.3)."""
  cfg = depth_cfg(world__boundary_mode='clamp', battery__idle_drain=0.0,
                  battery__speed_drain=0.0, episode__max_steps=100000,
                  maps__procedural__m_per_px=0.03, maps__procedural__size_m=40.0)
  env = BoatEnv(cfg, seed=0)
  env.reset()
  actions = np.random.default_rng(0).uniform(-1, 1, (3000, 2))
  start = time.perf_counter()
  for a in actions:
    env.step(a)
  rate = len(actions) / (time.perf_counter() - start)
  assert rate > 1000, f'{rate:.0f} steps/s'


# ---------------------------------------------------------------- I: placeholders

def test_placeholder_coral_share_and_holes():
  """Shipped placeholder settings (env plan §12.2 I): ~30-50 % coral, some unmapped holes."""
  shipped = load_config(merge=[PROCEDURAL]).maps.procedural
  cfg = make_cfg(maps__procedural__m_per_px=0.05,
                 maps__procedural__size_m=shipped.size_m,
                 maps__procedural__unmapped_holes=shipped.unmapped_holes)
  src = make_source(cfg, 'train')
  coral, unmapped = [], []
  for name in src.names():
    w = src.load_map(name)
    coral.append(w.value[w.mapped].mean())
    unmapped.append(1 - w.mapped.mean())
  assert 0.25 <= np.mean(coral) <= 0.55
  assert 0.03 <= np.mean(unmapped) <= 0.30


# ---------------------------------------------------------------- L: splits

def _site_map(root, site, name, left, top, size=30.0, crs='EPSG:32740'):
  n = 200
  world = WorldMap.from_arrays(
      np.full((n, n, 3), 120, np.uint8), size / n,
      value=np.full((n, n), 0.5, np.float32),
      meta={'crs': crs, 'top_left_m': [left, top], 'size_m': [size, size]})
  world.save(root / site / name, OUT)


def _splits_cfg(tmp_path, experiments, active, check=True, **over):
  path = tmp_path / 'splits.yaml'
  with open(path, 'w') as f:
    yaml.safe_dump({'active': active, 'check_overlap': check,
                    'experiments': experiments}, f, sort_keys=False)
  return make_cfg(maps__source='folder',
                  maps__folder={'root': str(tmp_path / 'maps'),
                                'splits_file': str(path), 'experiment': None,
                                'splits': {'train': [], 'eval': []},
                                'value_file': 'value.png'},
                  **over)


@pytest.fixture
def maps_root(tmp_path):
  root = tmp_path / 'maps'
  _site_map(root, 'REU-ST-LEU', 'f1_e0_n100', 0, 100)
  _site_map(root, 'REU-ST-LEU', 'f2_e30_n100', 30, 100)
  _site_map(root, 'REU-TROU-DEAU', 'f3_e1000_n100', 1000, 100)
  _site_map(root, 'REU-HERMITAGE', 'f4_e2000_n100', 2000, 100)
  _site_map(root, 'SYC-ALDABRA-1', 'f5_e0_n100', 0, 100, crs='EPSG:32738')
  return root


EXP = {'base': {'train': ['REU-ST-LEU'],
                'eval': {'trou': ['REU-TROU-DEAU'], 'herm': ['REU-HERMITAGE']}},
       'one_flight': {'train': ['REU-ST-LEU/f1_*'], 'eval': {'ald': ['SYC-ALDABRA-*']}},
       'leaky': {'train': ['REU-ST-LEU/f1_*'], 'eval': {'x': ['REU-ST-LEU/f2_*']}}}


def test_patterns_resolve(tmp_path, maps_root):
  cfg = _splits_cfg(tmp_path, EXP, 'base')
  maps = splits.resolved(cfg)
  assert maps['train'] == ['REU-ST-LEU/f1_e0_n100', 'REU-ST-LEU/f2_e30_n100']
  assert maps['eval/trou'] == ['REU-TROU-DEAU/f3_e1000_n100']
  assert make_source(cfg, 'eval').names() == [
      'REU-TROU-DEAU/f3_e1000_n100', 'REU-HERMITAGE/f4_e2000_n100']
  assert make_source(cfg, 'eval/herm').names() == ['REU-HERMITAGE/f4_e2000_n100']
  cfg = _splits_cfg(tmp_path, EXP, 'base',
                    maps__folder__experiment='one_flight')
  assert make_source(cfg, 'train').names() == ['REU-ST-LEU/f1_e0_n100']
  # Same UTM corner as f1 but another CRS (Aldabra): no overlap.
  assert make_source(cfg, 'eval').names() == ['SYC-ALDABRA-1/f5_e0_n100']


def test_unknown_experiment_and_set_fail(tmp_path, maps_root):
  cfg = _splits_cfg(tmp_path, EXP, 'nope')
  with pytest.raises(ValueError, match='nope'):
    make_source(cfg, 'train')
  cfg = _splits_cfg(tmp_path, EXP, 'base')
  with pytest.raises(ValueError, match='no eval set'):
    make_source(cfg, 'eval/other')


def test_overlap_check(tmp_path, maps_root):
  # f1 (0-30 m) and f2 (30-60 m) only touch: no shared ground.
  cfg = _splits_cfg(tmp_path, EXP, 'leaky')
  assert splits.overlaps(cfg) == []
  _site_map(maps_root, 'REU-ST-LEU', 'f2_e20_n100', 20, 100)   # shares 10 m
  with pytest.raises(ValueError, match='overlap'):
    make_source(cfg, 'train')
  cfg = _splits_cfg(tmp_path, EXP, 'leaky', check=False)
  make_source(cfg, 'train')


def test_eval_sets_tagged_separately(tmp_path, maps_root):
  cfg = _splits_cfg(tmp_path, EXP, 'base', world__min_mapped_frac=0.5)
  seen = {}
  for split in ('eval/trou', 'eval/herm', 'eval', 'train'):
    env = BoatEnv(cfg, seed=0, split=split)
    obs = env.reset()
    _, _, _, info = env.step(np.array([0.0, 0.0]))
    tags = obs['log']['eval_set']
    assert set(tags) == {'trou', 'herm'}
    seen[split] = (info['eval_set'], {k: float(v) for k, v in tags.items()})
  assert seen['eval/trou'] == ('trou', {'trou': 1.0, 'herm': 0.0})
  assert seen['eval/herm'] == ('herm', {'trou': 0.0, 'herm': 1.0})
  assert seen['eval'][0] in ('trou', 'herm')
  assert seen['train'] == (None, {'trou': 0.0, 'herm': 0.0})


def test_dreamer_logs_eval_sets_separately(tmp_path, maps_root):
  pytest.importorskip('embodied')
  from embodied.envs import boat as boat_env
  from embodied.run.train_eval import _pop_eval_set
  cfg = _splits_cfg(tmp_path, EXP, 'base', world__min_mapped_frac=0.5)
  env_yaml = tmp_path / 'env.yaml'
  from boatsim.config import plain
  with open(env_yaml, 'w') as f:
    yaml.safe_dump(plain({k: v for k, v in cfg.items()
                          if k not in ('derived', '_sources')}), f,
                   sort_keys=False)
  names = []
  for i in range(2):
    env = boat_env.Boat('boat_x', str(env_yaml), seed=i, split='eval',
                        eval_index=i, logdir=tmp_path / 'log' / f'env{i}')
    obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
    tags = {k: v for k, v in obs.items() if k.startswith('log/eval_set/')}
    result = {f'{k}/max': v for k, v in tags.items()}
    result['score'] = 1.0
    names.append(_pop_eval_set(result))
    assert list(result) == ['score']
  assert names == ['trou', 'herm']
  exp = yaml.safe_load(open(tmp_path / 'log' / 'boatsim' / 'experiment.yaml'))
  assert exp['experiment'] == 'base'
  assert exp['maps']['eval/herm'] == ['REU-HERMITAGE/f4_e2000_n100']


def test_eval_set_without_maps_is_skipped(tmp_path, maps_root):
  # A site not processed yet (no maps) must not crash the eval envs.
  exp = {'base': {'train': ['REU-ST-LEU'],
                  'eval': {'trou': ['REU-TROU-DEAU'], 'none': ['REU-NOT-BUILT']}}}
  cfg = _splits_cfg(tmp_path, exp, 'base')
  with pytest.warns(UserWarning, match='none'):
    assert splits.ready_eval_sets(cfg) == ['trou']
  assert splits.eval_set_names(cfg) == ['trou', 'none']  # log keys keep both
