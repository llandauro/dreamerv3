"""BoatEnv: the survey task as a gym environment (old gym API).

  reset() -> obs
  step(action) -> obs, reward, done, info      info['is_terminal'] marks a
                                               real ending (battery empty or
                                               fence crossed), not a time-out

Only this file knows about gym, and only gym.spaces is used, so it works with
DreamerV3's FromGym adapter (pass an instance, never gym.make).
"""

import gym
import numpy as np

from boatsim import splits
from boatsim.camera import Camera
from boatsim.config import load_config
from boatsim.coverage import Coverage
from boatsim.dynamics import Dynamics
from boatsim.maps import MapLibrary
from boatsim.reward import Reward
from boatsim.sensors import Battery, Sensors


class BoatEnv(gym.Env):

  metadata = {'render_modes': ['rgb_array']}

  def __init__(self, cfg=None, seed=None, split='train'):
    self.cfg = cfg if cfg is not None else load_config()
    self.split = split
    self.rng = np.random.default_rng(seed)
    self.library = MapLibrary(self.cfg, split)
    # Eval sets of the experiment (env plan §12.2 L): each episode carries a
    # 0/1 tag per set, log/eval_set/<name>, so DreamerV3 can score the sets
    # separately. Train maps and sources without sets have all tags 0.
    self.eval_sets = splits.eval_set_names(self.cfg)
    self._map_set = (splits.set_of_maps(self.cfg)
                     if self.eval_sets and split != 'train' else {})
    self.dynamics = Dynamics(self.cfg)
    self.camera = Camera(self.cfg)
    self.sensors = Sensors(self.cfg)
    self.battery = Battery(self.cfg)
    self.coverage = Coverage(self.cfg)
    self.reward_fn = Reward(self.cfg)
    self.window = None
    self.steps = 0
    self.path = []
    self._done = True

    n = self.cfg.camera.size_px
    img = gym.spaces.Box(0, 255, (n, n, 3), np.uint8)
    vec = lambda k: gym.spaces.Box(-np.inf, np.inf, (k,), np.float32)
    scalar = gym.spaces.Box(-np.inf, np.inf, (), np.float32)
    self.observation_space = gym.spaces.Dict({
        'image': img,
        'coverage': img,
        'gps': vec(2),
        'heading': gym.spaces.Box(-1, 1, (2,), np.float32),
        'velocity': vec(2),
        'battery': gym.spaces.Box(0, 1, (1,), np.float32),
        'log': gym.spaces.Dict({
            'coverage': scalar, 'value_found': scalar,
            'energy': scalar, 'outside': scalar, 'unmapped': scalar,
            'footprint_m': scalar, 'camera_upsampled': scalar,
            **({'eval_set': gym.spaces.Dict(
                {name: scalar for name in self.eval_sets})}
               if self.eval_sets else {})}),
    })
    self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

  # ---------------------------------------------------------------- episode

  def reset(self, seed=None, options=None):
    if seed is not None:
      self.rng = np.random.default_rng(seed)
    self.window = self.library.sample_window(self.rng)
    self.coverage.reset(self.window)
    self.camera.reset(self.window)
    self.battery.reset()
    pose = self._start_pose()
    state = self.dynamics.reset(pose, self.rng)
    self.steps = 0
    self.path = [state.pos.copy()]
    self._done = False
    # What the camera sees at the start counts as seen but earns no reward
    # (DreamerV3 ignores the reward of the first step).
    self.camera.follow_depth(self.window, state.x, state.y)
    self.coverage.update(state.x, state.y, state.psi, self.camera.footprint)
    return self._obs(state, 0.0, *self._outside(state))

  def step(self, action):
    if self._done:
      raise RuntimeError('step() after the episode ended; call reset()')
    w = self.cfg.world
    state = self.dynamics.step(action)
    exited = False
    if self._beyond_fence(state):
      if w.boundary_mode == 'clamp':
        lo, hi = -w.hard_boundary_m, w.area_m + w.hard_boundary_m
        self.dynamics.set_position(np.clip(state.x, lo, hi),
                                   np.clip(state.y, lo, hi))
        state = self.dynamics.state
      else:
        exited = True
    self.steps += 1
    self.path.append(state.pos.copy())
    footprint = self.camera.follow_depth(self.window, state.x, state.y)
    _, new_value = self.coverage.update(state.x, state.y, state.psi, footprint)
    self.battery.drain(state.speed)
    outside, unmapped = self._outside(state)
    reward, terms = self.reward_fn(new_value, state, outside, unmapped, exited)
    terminal = exited or self.battery.empty
    timeout = self.steps >= self.cfg.episode.max_steps
    self._done = terminal or timeout
    obs = self._obs(state, self.reward_fn.energy(state), outside, unmapped)
    info = {
        'is_terminal': bool(terminal),
        'reason': ('exited' if exited else 'battery' if self.battery.empty
                   else 'timeout' if timeout else None),
        'pose': (state.x, state.y, state.psi),
        'reward_terms': terms,
        'map': self.window.map_name,
        'eval_set': self._map_set.get(self.window.map_name),
        'footprint_m': footprint,
    }
    return obs, float(reward), bool(self._done), info

  # ---------------------------------------------------------------- helpers

  def _start_pose(self):
    w = self.cfg.world
    lo, hi = w.start_margin_m, w.area_m - w.start_margin_m
    for _ in range(w.window_tries):
      x, y = self.rng.uniform(lo, hi, 2)
      col, row = self.window.to_px([x, y])
      if self.window.mapped[row, col]:
        break
    return x, y, self.rng.uniform(-np.pi, np.pi)

  def _outside(self, state):
    """(outside the survey window, over unmapped seafloor inside it)."""
    a = self.cfg.world.area_m
    if not (0 <= state.x < a and 0 <= state.y < a):
      return True, False
    col, row = self.window.to_px(state.pos)
    return False, not self.window.mapped[row, col]

  def _beyond_fence(self, state):
    w = self.cfg.world
    lo, hi = -w.hard_boundary_m, w.area_m + w.hard_boundary_m
    return not (lo <= state.x <= hi and lo <= state.y <= hi)

  def _obs(self, state, energy, outside, unmapped):
    obs = self.sensors.read(state, self.battery.level, self.rng)
    obs['image'] = self.camera.observe(
        self.window, state.x, state.y, state.psi, self.rng)
    obs['coverage'] = self.coverage.image(state.x, state.y, state.psi)
    f32 = np.float32
    obs['log'] = {
        'coverage': f32(self.coverage.seen_frac),
        'value_found': f32(self.coverage.value_frac),
        'energy': f32(energy),
        'outside': f32(outside),
        'unmapped': f32(unmapped),
        'footprint_m': f32(self.camera.footprint),
        # 1 when the map is coarser than the camera's sample spacing and the
        # image was upsampled (env plan §12.2 A/B); its mean is the share.
        'camera_upsampled': f32(self.camera.last_upsampled),
    }
    if self.eval_sets:
      current = self._map_set.get(self.window.map_name)
      obs['log']['eval_set'] = {name: f32(name == current)
                                for name in self.eval_sets}
    return obs

  def render(self, mode='rgb_array'):
    from boatsim.render import render_topdown
    return render_topdown(self)

  def close(self):
    pass
