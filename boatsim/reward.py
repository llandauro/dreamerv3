"""Reward (env plan §5). Settings: env.yaml -> reward.

  r = area_weight     * value of newly seen cells / cells_per_footprint
    - energy_weight   * ((v / v_max)^2 + turn_energy_share * |w / w_max|)
    - outside_penalty * (outside the survey area or over unmapped seafloor)
    - exit_penalty    * (crossed the hard boundary; boundary_mode terminate)

The first term is m^2 of coral seen, in units of one footprint: +1 for a
whole footprint of new, fully valuable seafloor.
"""


class Reward:

  def __init__(self, cfg):
    self.r = cfg.reward
    self.cells_per_footprint = cfg.derived.cells_per_footprint
    self.max_speed = cfg.dynamics.max_speed
    self.max_turn = cfg.dynamics.max_turn_rate

  def energy(self, state):
    return ((state.speed / self.max_speed) ** 2 +
            self.r.turn_energy_share * abs(state.turn_rate / self.max_turn))

  def __call__(self, new_value, state, outside, exited):
    r = self.r
    terms = {
        'area': r.area_weight * new_value / self.cells_per_footprint,
        'energy': -r.energy_weight * self.energy(state),
        'outside': -r.outside_penalty * float(outside),
        'exit': -r.exit_penalty * float(exited),
    }
    return sum(terms.values()), terms
