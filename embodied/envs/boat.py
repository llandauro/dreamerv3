"""BoatSim survey task for DreamerV3 (see boatsim/docs/boat_env_plan.md).

Task name boat_<anything>, e.g. boat_survey. The task part is not used: the
map source and every simulator setting come from env_config (env.yaml).

splits: experiment name in boatsim/configs/splits.yaml ('' = its active one).
Eval envs get eval_index from make_eval_env: env i evaluates the
experiment's eval set i mod (number of sets), so every set is scored, and
logged, on its own (env plan §12.2 L). Needs eval_envs >= number of sets.
Sets with no maps on disk yet are skipped (splits.ready_eval_sets).
"""

import pathlib

import yaml

from embodied.envs import from_gym


def Boat(task, env_config=None, data_config=None, seed=None, split='train',
         logdir=None, splits='', eval_index=None):
  from boatsim import splits as splits_mod
  from boatsim.config import load_config
  from boatsim.env import BoatEnv
  del task
  overrides = {'maps.folder.experiment': splits} if splits else None
  cfg = load_config(env_config or None, data_config or None, overrides)
  sets = splits_mod.ready_eval_sets(cfg)  # sets with no maps yet are skipped
  if split == 'eval' and sets and eval_index is not None:
    split = f'eval/{sets[int(eval_index) % len(sets)]}'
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
  from boatsim import splits as splits_mod
  summary = splits_mod.summary(cfg)
  if summary:  # experiment name and the resolved map lists (env plan §12.2 L)
    with open(folder / 'experiment.yaml', 'w') as f:
      yaml.safe_dump(plain(summary), f, sort_keys=False)
  with open(tmp, 'w') as f:
    yaml.safe_dump(plain(config), f, sort_keys=False)
  tmp.replace(target)
