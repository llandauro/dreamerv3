"""Kinematic boat: commanded speed and turn rate with first-order lag, plus a
water current. All settings in env.yaml -> dynamics.

Frame: window metres, x right, y down (see maps.py). Heading psi = 0 points
along +x; positive psi turns clockwise on screen (towards +y). The boat moves
along (cos psi, sin psi).

Interface (kept small so Gazebo/ArduPilot can replace this class later):
  reset(pose, rng)  pose = (x, y, psi)
  step(action)      action in [-1, 1]^2 -> State
"""

import dataclasses

import numpy as np


@dataclasses.dataclass
class State:
  x: float
  y: float
  psi: float
  speed: float      # m/s through the water, >= 0
  turn_rate: float  # rad/s

  @property
  def pos(self):
    return np.array([self.x, self.y])


def _lag(current, target, tau, dt):
  """Exact first-order step towards target; never overshoots."""
  return target + (current - target) * np.exp(-dt / tau)


class Dynamics:

  def __init__(self, cfg):
    self.c = cfg.dynamics
    self.state = None
    self.current = np.zeros(2)
    self.rng = None

  def command(self, action):
    """Action in [-1, 1]^2 -> (commanded speed, commanded turn rate)."""
    a = np.clip(np.asarray(action, np.float64), -1, 1)
    c = self.c
    speed = c.min_speed + (a[0] + 1) / 2 * (c.max_speed - c.min_speed)
    return speed, a[1] * c.max_turn_rate

  def reset(self, pose, rng):
    self.rng = rng
    x, y, psi = pose
    self.state = State(float(x), float(y), float(psi), 0.0, 0.0)
    mag = rng.uniform(0, self.c.current_max)
    ang = rng.uniform(0, 2 * np.pi)
    self.current = mag * np.array([np.cos(ang), np.sin(ang)])
    return self.state

  def step(self, action):
    c, s = self.c, self.state
    dt = c.dt_s
    v_cmd, w_cmd = self.command(action)
    tau_v = c.tau_speed_s if v_cmd > s.speed else c.tau_brake_s
    speed = max(0.0, _lag(s.speed, v_cmd, tau_v, dt))
    turn = _lag(s.turn_rate, w_cmd, c.tau_turn_s, dt)
    # Integrate with the mean heading over the step.
    psi_mid = s.psi + 0.5 * turn * dt
    psi = (s.psi + turn * dt + np.pi) % (2 * np.pi) - np.pi
    drift = self.current + self.rng.normal(0, c.current_noise, 2)
    x = s.x + (speed * np.cos(psi_mid) + drift[0]) * dt
    y = s.y + (speed * np.sin(psi_mid) + drift[1]) * dt
    self.state = State(float(x), float(y), float(psi), float(speed),
                       float(turn))
    return self.state

  def set_position(self, x, y):
    """Used by the hard boundary in clamp mode."""
    self.state = dataclasses.replace(self.state, x=float(x), y=float(y))
