import warnings

import pytest

from boatsim.config import load_config

warnings.filterwarnings('ignore', message='.*Gym has been unmaintained.*')

# Small, fast placeholder maps for tests.
SMALL = {
    'maps.source': 'procedural',
    'maps.procedural.maps': {'train': 2, 'eval': 1},
    'maps.procedural.size_m': 48.0,
}


def make_cfg(**overrides):
  over = dict(SMALL)
  over.update({k.replace('__', '.'): v for k, v in overrides.items()})
  return load_config(overrides=over)


@pytest.fixture
def cfg():
  return make_cfg()


@pytest.fixture
def still_cfg():
  """No current and no sensor noise: motion is exactly the commanded one."""
  return make_cfg(dynamics__current_max=0.0, dynamics__current_noise=0.0)
