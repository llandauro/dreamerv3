"""Noisy sensor readings and the battery. Settings: env.yaml -> sensors, battery.

All readings are in the window frame (maps.py), so a randomly rotated window
gives the agent no fixed compass direction to memorise.
  gps       position + N(0, gps_noise_m) per axis, scaled so the survey area
            spans [-1, 1] (beyond it inside the fence)
  heading   sin, cos of psi + N(0, heading_noise_rad)
  velocity  speed / max_speed and turn rate / max_turn_rate, with noise
  battery   fraction left
Noise is independent each step (env plan §1).
"""

import numpy as np


class Sensors:

  def __init__(self, cfg):
    self.s = cfg.sensors
    self.d = cfg.dynamics
    self.area_m = cfg.world.area_m

  def read(self, state, battery, rng):
    s = self.s
    pos = state.pos + rng.normal(0, s.gps_noise_m, 2)
    psi = state.psi + rng.normal(0, s.heading_noise_rad)
    speed = state.speed + rng.normal(0, s.speed_noise)
    turn = state.turn_rate + rng.normal(0, s.turn_noise)
    return {
        'gps': (2 * pos / self.area_m - 1).astype(np.float32),
        'heading': np.array([np.sin(psi), np.cos(psi)], np.float32),
        'velocity': np.array([speed / self.d.max_speed,
                              turn / self.d.max_turn_rate], np.float32),
        'battery': np.array([battery], np.float32),
    }

  def gps_to_metres(self, gps):
    """Inverse of the gps scaling, for scripted policies."""
    return (np.asarray(gps) + 1) * self.area_m / 2


class Battery:

  def __init__(self, cfg):
    self.b = cfg.battery
    self.max_speed = cfg.dynamics.max_speed
    self.level = 1.0

  def reset(self):
    self.level = 1.0

  def drain(self, speed):
    used = self.b.idle_drain + self.b.speed_drain * (speed / self.max_speed) ** 2
    self.level = max(0.0, self.level - used)
    return used

  @property
  def empty(self):
    return self.level <= 0.0
