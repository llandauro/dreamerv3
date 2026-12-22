"""BoatSim survey task for DreamerV3 (see boatsim/docs/boat_env_plan.md).

Task name boat_<anything>, e.g. boat_survey. The task part is not used: the
map source and every simulator setting come from env_config (env.yaml).
"""

import pathlib

import yaml

from embodied.envs import from_gym


def Boat(task, env_config=None, data_config=None, seed=None, split='train',
         logdir=None):
  from boatsim.config import load_config
  from boatsim.env import BoatEnv
  del task
  cfg = load_config(env_config or None, data_config or None)
  if logdir:
    _save_config(cfg, pathlib.Path(str(logdir)).parent / 'boatsim')
  return from_gym.FromGym(BoatEnv(cfg, seed=seed, split=split))


def _save_config(cfg, folder):
  """Record the exact settings of this run once (env plan §1b)."""
  from boatsim.config import plain
  folder.mkdir(parents=True, exist_ok=True)
  target = folder / 'config.yaml'
  if target.exists():
    return
  config = {k: v for k, v in cfg.items() if k not in ('derived', '_sources')}
  tmp = folder / f'.config.{id(cfg)}.tmp'
  with open(folder / 'derived.yaml', 'w') as f:
    yaml.safe_dump(plain(cfg.derived), f, sort_keys=False)
  with open(folder / 'sources.yaml', 'w') as f:
    yaml.safe_dump(plain(cfg._sources), f, sort_keys=False)
  with open(tmp, 'w') as f:
    yaml.safe_dump(plain(config), f, sort_keys=False)
  tmp.replace(target)
