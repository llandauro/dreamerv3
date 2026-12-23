"""Reward (env plan §5, §12.2 D, F). Settings: env.yaml -> reward.

  r = area_weight      * value of newly seen cells * cell_m^2
    - energy_weight    * ((v / v_max)^2 + turn_energy_share * |w / w_max|)
    - outside_penalty  * (outside the survey window)
    - unmapped_penalty * (inside the window, over unmapped seafloor)
    - exit_penalty     * (crossed the hard boundary; boundary_mode terminate)

The first term is m^2 of coral seen: +area_weight per m^2 of new, fully
valuable seafloor, whatever the footprint size.
"""


class Reward:

  def __init__(self, cfg):
    self.r = cfg.reward
    self.cell_m2 = cfg.coverage.cell_m ** 2
    self.max_speed = cfg.dynamics.max_speed
    self.max_turn = cfg.dynamics.max_turn_rate

  def energy(self, state):
    return ((state.speed / self.max_speed) ** 2 +
            self.r.turn_energy_share * abs(state.turn_rate / self.max_turn))

  def __call__(self, new_value, state, outside, unmapped, exited):
    r = self.r
    terms = {
        'area': r.area_weight * new_value * self.cell_m2,
        'energy': -r.energy_weight * self.energy(state),
        'outside': -r.outside_penalty * float(outside),
        'unmapped': -r.unmapped_penalty * float(unmapped),
        'exit': -r.exit_penalty * float(exited),
    }
    return sum(terms.values()), terms
