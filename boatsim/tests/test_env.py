"""Unit and smoke tests for the simulator (env plan §8)."""

import time

import numpy as np
import pytest

from boatsim.camera import Camera
from boatsim.coverage import Coverage
from boatsim.dynamics import Dynamics, _lag
from boatsim.env import BoatEnv
from boatsim.maps import Window, build_pyramid, pyramid_depth, window_geometry
from boatsim.tests.conftest import make_cfg

STOP = np.array([-1.0, 0.0])
FULL = np.array([1.0, 0.0])


def _random_window(cfg, seed=0, res=None):
  res = res or cfg.derived.camera_m_per_px
  margin_px, area_px, n = window_geometry(cfg, res)
  rng = np.random.default_rng(seed)
  rgb = rng.integers(0, 256, (n, n, 3), dtype=np.uint8)
  mapped = np.ones((n, n), bool)
  value = rng.uniform(0, 1, (n, n)).astype(np.float32)
  return Window(rgb, mapped, value, res, margin_px, area_px, 'test',
                np.zeros(2), 0.0,
                levels=build_pyramid(rgb, pyramid_depth(cfg, res)))


# ---------------------------------------------------------------- camera

def test_camera_crop_matches_raster_and_rotates(cfg):
  win = _random_window(cfg)
  cam = Camera(cfg)
  res, n = win.res, cfg.camera.size_px
  # Put the boat on a pixel corner so every sample hits a pixel centre.
  col0, row0 = 400, 380
  x, y = col0 * res - win.margin_m, row0 * res - win.margin_m
  up = cam.observe(win, x, y, -np.pi / 2)            # facing image-up
  patch = win.rgb[row0 - n // 2:row0 + n // 2, col0 - n // 2:col0 + n // 2]
  np.testing.assert_array_equal(up, patch)
  right = cam.observe(win, x, y, 0.0)                # facing +x
  np.testing.assert_array_equal(right, np.rot90(patch, 1))


def test_camera_outside_raster_is_outside_colour(cfg):
  win = _random_window(cfg)
  img = Camera(cfg).observe(win, -1000.0, -1000.0, 0.0)
  assert (img == np.asarray(cfg.world.outside_rgb, np.uint8)).all()


# ---------------------------------------------------------------- coverage

def test_footprint_cell_count(cfg):
  cov = Coverage(cfg)
  cov.reset(_random_window(cfg))
  f = cfg.camera.footprint_m
  new, _ = cov.update(cfg.world.area_m / 2, cfg.world.area_m / 2, 0.0, f)
  assert new == round(f / cfg.coverage.cell_m) ** 2
  assert cov.update(cfg.world.area_m / 2, cfg.world.area_m / 2, 0.0, f) == (0, 0.0)


def test_standing_still_sees_nothing_new(still_cfg):
  env = BoatEnv(still_cfg, seed=1)
  env.reset()
  for _ in range(5):
    obs, r, done, info = env.step(STOP)
  assert info['reward_terms']['area'] == 0.0
  assert obs['log']['coverage'] <= 1.0


def test_coverage_image_matches_grid(cfg):
  cov = Coverage(cfg)
  cov.reset(_random_window(cfg))
  rng = np.random.default_rng(0)
  for _ in range(30):
    cov.update(*rng.uniform(0, cfg.world.area_m, 2), rng.uniform(-3, 3),
               cfg.camera.footprint_m)
  n, b = cfg.coverage.obs_size_px, cfg.derived.cells_per_obs_px
  full = np.round(cov.seen.reshape(n, b, n, b).mean((1, 3)) * 255)
  np.testing.assert_array_equal(cov.image(5, 5, 0)[..., 0], full)
  assert cov.seen_frac == pytest.approx(cov.seen.mean())


# ---------------------------------------------------------------- reward

def test_area_reward_bounded_by_map_value_and_no_double_pay(cfg):
  env = BoatEnv(cfg, seed=2)
  env.reset()
  rng = np.random.default_rng(0)
  area = 0.0
  done = False
  while not done:
    _, _, done, info = env.step(rng.uniform(-1, 1, 2))
    area += info['reward_terms']['area']
  bound = (env.coverage.total_value * cfg.reward.area_weight *
           cfg.coverage.cell_m ** 2)
  assert area <= bound + 1e-6


def test_full_new_footprint_pays_area_weight(cfg):
  win = _random_window(cfg)
  win.value[:] = 1.0
  cov = Coverage(cfg)
  cov.reset(win)
  f = cfg.camera.footprint_m
  _, value = cov.update(cfg.world.area_m / 2, cfg.world.area_m / 2, 0.0, f)
  from boatsim.reward import Reward
  from boatsim.dynamics import State
  r, terms = Reward(cfg)(value, State(0, 0, 0, 0, 0), False, False, False)
  # Reward per m^2 (env plan §12.2 D): a whole new coral footprint pays f^2.
  assert terms['area'] == pytest.approx(cfg.reward.area_weight * f * f)


# ---------------------------------------------------------------- dynamics

def test_zero_thrust_only_drifts(cfg):
  dyn = Dynamics(cfg)
  dyn.reset((10.0, 10.0, 0.3), np.random.default_rng(0))
  start = dyn.state.pos
  for _ in range(10):
    s = dyn.step(STOP)
    assert s.speed == 0.0
  drift = np.linalg.norm(s.pos - start)
  dt, c = cfg.dynamics.dt_s, cfg.dynamics
  assert drift <= 10 * dt * (c.current_max + 5 * c.current_noise)


def test_full_forward_distance(still_cfg):
  c = still_cfg.dynamics
  dyn = Dynamics(still_cfg)
  dyn.reset((0.0, 0.0, 0.0), np.random.default_rng(0))
  steps = int(round(10 / c.dt_s))
  v, expected = 0.0, 0.0
  for _ in range(steps):
    v = _lag(v, c.max_speed, c.tau_speed_s, c.dt_s)
    expected += v * c.dt_s
    dyn.step(FULL)
  assert dyn.state.x == pytest.approx(expected)
  assert dyn.state.y == pytest.approx(0.0, abs=1e-9)


def test_braking_uses_tau_brake_and_stays_non_negative():
  cfg = make_cfg(dynamics__current_max=0.0, dynamics__current_noise=0.0,
                 dynamics__tau_brake_s=0.5, dynamics__tau_speed_s=4.0)
  c = cfg.dynamics
  dyn = Dynamics(cfg)
  dyn.reset((0.0, 0.0, 0.0), np.random.default_rng(0))
  for _ in range(50):
    dyn.step(FULL)
  v0 = dyn.state.speed
  s = dyn.step(STOP)
  assert s.speed == pytest.approx(v0 * np.exp(-c.dt_s / c.tau_brake_s))
  for _ in range(30):
    assert dyn.step(STOP).speed >= 0.0


# ---------------------------------------------------------------- episode end

def test_battery_empty_is_terminal():
  cfg = make_cfg(battery__idle_drain=0.3)
  env = BoatEnv(cfg, seed=0)
  env.reset()
  done = False
  while not done:
    _, _, done, info = env.step(STOP)
  assert info['is_terminal'] and info['reason'] == 'battery'
  assert env.steps == 4


def test_crossing_fence_terminates(cfg):
  env = BoatEnv(cfg, seed=0)
  env.reset()
  env.dynamics.set_position(-cfg.world.hard_boundary_m - 1, 10.0)
  _, r, done, info = env.step(STOP)
  assert done and info['is_terminal'] and info['reason'] == 'exited'
  assert info['reward_terms']['exit'] == -cfg.reward.exit_penalty


def test_clamp_holds_boat_at_fence():
  cfg = make_cfg(world__boundary_mode='clamp')
  env = BoatEnv(cfg, seed=0)
  env.reset()
  fence = cfg.world.hard_boundary_m
  env.dynamics.set_position(-fence - 3, 10.0)
  _, _, done, info = env.step(STOP)
  assert not done
  assert env.dynamics.state.x >= -fence
  assert info['reward_terms']['exit'] == 0.0


def test_step_limit_is_not_terminal():
  cfg = make_cfg(episode__max_steps=5, world__boundary_mode='clamp')
  env = BoatEnv(cfg, seed=0)
  env.reset()
  for _ in range(5):
    _, _, done, info = env.step(STOP)
  assert done and not info['is_terminal'] and info['reason'] == 'timeout'


# ---------------------------------------------------------------- determinism

def _rollout(cfg, seed, steps=50):
  env = BoatEnv(cfg, seed=seed)
  out = [env.reset()]
  rng = np.random.default_rng(123)
  for _ in range(steps):
    obs, r, done, _ = env.step(rng.uniform(-1, 1, 2))
    out.append((obs, r))
    if done:
      out.append(env.reset())
  return out


def _flat(x):
  if isinstance(x, dict):
    return [v for k in sorted(x) for v in _flat(x[k])]
  if isinstance(x, (tuple, list)):
    return [v for e in x for v in _flat(e)]
  return [np.asarray(x)]


def test_same_seed_same_episode(cfg):
  a, b = _flat(_rollout(cfg, 7)), _flat(_rollout(cfg, 7))
  assert all(np.array_equal(x, y) for x, y in zip(a, b))
  c = _flat(_rollout(cfg, 8))
  assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_train_and_eval_maps_differ(cfg):
  train = BoatEnv(cfg, seed=0, split='train').library.names
  eval_ = BoatEnv(cfg, seed=0, split='eval').library.names
  assert not set(train) & set(eval_)


# ---------------------------------------------------------------- DreamerV3

def test_spaces_through_dreamer_adapter(cfg):
  embodied = pytest.importorskip('embodied')
  from embodied.envs.from_gym import FromGym
  env = embodied.wrappers.CheckSpaces(FromGym(BoatEnv(cfg, seed=0)))
  assert env.obs_space['image'].shape == env.obs_space['coverage'].shape
  for key in ('log/coverage', 'log/value_found', 'log/energy', 'log/outside'):
    assert env.obs_space[key].shape == ()
  rng = np.random.default_rng(0)
  act = {'action': np.zeros(2, np.float32), 'reset': True}
  for _ in range(1000):
    obs = env.step(act)
    act = {'action': rng.uniform(-1, 1, 2).astype(np.float32), 'reset': False}
  assert obs['image'].dtype == np.uint8


def test_render(cfg):
  env = BoatEnv(cfg, seed=0)
  env.reset()
  env.step(FULL)
  img = env.render()
  assert img.shape == (cfg.render.size_px, cfg.render.size_px, 3)


def test_speed():
  """Env must not slow down training: > 1000 steps/s on one core (plan §8)."""
  cfg = make_cfg(world__boundary_mode='clamp', battery__idle_drain=0.0,
                 battery__speed_drain=0.0, episode__max_steps=100000)
  env = BoatEnv(cfg, seed=0)
  env.reset()
  rng = np.random.default_rng(0)
  actions = rng.uniform(-1, 1, (3000, 2))
  start = time.perf_counter()
  for a in actions:
    env.step(a)
  rate = len(actions) / (time.perf_counter() - start)
  assert rate > 1000, f'{rate:.0f} steps/s'
