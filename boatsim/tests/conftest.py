import warnings

import pytest

from boatsim.config import load_config

warnings.filterwarnings('ignore', message='.*Gym has been unmaintained.*')

# Small, fast placeholder maps for tests. The older tests run the camera in
# fixed mode at 4 m (env plan §12.3 "fixed mode unchanged"); depth mode has
# its own tests (DEPTH).
SMALL = {
    'maps.source': 'procedural',
    'camera.footprint_mode': 'fixed',
    'camera.footprint_m': 4.0,
    'maps.procedural.maps': {'train': 2, 'eval': 1},
    'maps.procedural.size_m': 48.0,
    'maps.procedural.m_per_px': None,   # camera spacing: 6.25 cm at 4 m, fast
}


DEPTH = {'camera.footprint_mode': 'depth', 'camera.footprint_m': 1.0}


# Placeholder map settings (moved out of env.yaml when maps.source became folder).
PROCEDURAL = 'boatsim/tests/procedural.yaml'


def make_cfg(**overrides):
  over = dict(SMALL)
  over.update({k.replace('__', '.'): v for k, v in overrides.items()})
  return load_config(overrides=over, merge=[PROCEDURAL])


@pytest.fixture
def cfg():
  return make_cfg()


@pytest.fixture
def still_cfg():
  """No current and no sensor noise: motion is exactly the commanded one."""
  return make_cfg(dynamics__current_max=0.0, dynamics__current_noise=0.0)
