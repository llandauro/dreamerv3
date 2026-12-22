"""Scripted policies that use only the agent's own observations.
Settings: env.yaml -> baselines."""

import numpy as np


class RandomPolicy:

  def __init__(self, cfg, rng):
    self.rng = rng

  def reset(self, obs):
    pass

  def __call__(self, obs):
    return self.rng.uniform(-1, 1, 2)


class LawnmowerPolicy:
  """Straight lanes across the survey area, lane_spacing_frac x footprint
  apart, starting from the corner nearest the boat; repeats when done."""

  def __init__(self, cfg, rng):
    self.cfg = cfg
    self.b = cfg.baselines.lawnmower
    self.waypoints, self.index = [], 0

  def _plan(self, pos):
    area = self.cfg.world.area_m
    half = self.cfg.camera.footprint_m / 2
    spacing = self.b.lane_spacing_frac * self.cfg.camera.footprint_m
    lanes = np.arange(half, area - half + 1e-9, spacing)
    ends = (half, area - half)
    flip_x = pos[0] > area / 2
    flip_y = pos[1] > area / 2
    if flip_y:
      lanes = lanes[::-1]
    points = []
    for i, y in enumerate(lanes):
      xs = ends if (i % 2 == 0) != flip_x else ends[::-1]
      points += [(xs[0], y), (xs[1], y)]
    return [np.array(p) for p in points]

  def reset(self, obs):
    from boatsim.sensors import Sensors
    self.sensors = Sensors(self.cfg)
    self.waypoints = self._plan(self.sensors.gps_to_metres(obs['gps']))
    self.index = 0

  def __call__(self, obs):
    pos = self.sensors.gps_to_metres(obs['gps'])
    psi = np.arctan2(obs['heading'][0], obs['heading'][1])
    target = self.waypoints[self.index]
    if np.linalg.norm(target - pos) < self.b.waypoint_tolerance_m:
      self.index = (self.index + 1) % len(self.waypoints)
      target = self.waypoints[self.index]
    d = target - pos
    err = (np.arctan2(d[1], d[0]) - psi + np.pi) % (2 * np.pi) - np.pi
    turn = np.clip(self.b.heading_gain * err, -1, 1)
    speed = self.b.speed_frac * max(0.0, np.cos(err))  # slow down to turn
    return np.array([2 * speed - 1, turn])


POLICIES = {'random': RandomPolicy, 'lawnmower': LawnmowerPolicy}
