"""Random and lawnmower baselines with the same metrics as DreamerV3 (plan §7).

  .venv/bin/python -m boatsim.tools.baselines [--split eval] [--splits NAME] [--out results.json]

Episodes and seed come from env.yaml -> baselines. With a splits file
(maps.source: folder), --split eval scores every eval set of the experiment
separately (env plan §12.2 L); --split eval/<set> scores one.
"""

import argparse
import collections
import json

import numpy as np

from boatsim import splits
from boatsim.config import load_config
from boatsim.env import BoatEnv
from boatsim.tools.policies import POLICIES


def run(cfg, policy_name, split, episodes, seed):
  env = BoatEnv(cfg, seed=seed, split=split)
  policy = POLICIES[policy_name](cfg, np.random.default_rng(seed + 1))
  rows = []
  for _ in range(episodes):
    obs = env.reset()
    policy.reset(obs)
    ret, done = 0.0, False
    while not done:
      obs, r, done, info = env.step(policy(obs))
      ret += r
    rows.append({
        'return': ret,
        'value_found': float(obs['log']['value_found']),
        'coverage': float(obs['log']['coverage']),
        'length': env.steps,
        'reason': info['reason'],
        'map': info['map'],
    })
  return rows


def summarise(rows):
  out = {}
  for key in ('return', 'value_found', 'coverage', 'length'):
    vals = np.array([r[key] for r in rows], np.float64)
    out[key] = {'mean': float(vals.mean()), 'std': float(vals.std())}
  out['reasons'] = dict(collections.Counter(r['reason'] for r in rows))
  return out


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--env-config', default=None)
  p.add_argument('--split', default='eval', help="train, eval or eval/<set>")
  p.add_argument('--splits', default=None,
                 help='experiment in the splits file (default: its active one)')
  p.add_argument('--policies', nargs='+', default=list(POLICIES))
  p.add_argument('--episodes', type=int, default=None,
                 help='default: baselines.episodes in env.yaml')
  p.add_argument('--out', default=None, help='write per-episode JSON here')
  args = p.parse_args()
  over = {'maps.folder.experiment': args.splits} if args.splits else None
  cfg = load_config(args.env_config, overrides=over)
  episodes = args.episodes or cfg.baselines.episodes
  sets = splits.ready_eval_sets(cfg)  # sets with no maps yet are skipped
  split_list = ([f'eval/{s}' for s in sets] if args.split == 'eval' and sets
                else [args.split])
  results = {}
  for split in split_list:
    for name in args.policies:
      rows = run(cfg, name, split, episodes, cfg.baselines.seed)
      key = name if len(split_list) == 1 else f'{split}/{name}'
      results[key] = {'summary': summarise(rows), 'episodes': rows}
      s = results[key]['summary']
      print(f'{key:24s} return {s["return"]["mean"]:7.2f} ± {s["return"]["std"]:5.2f}'
            f'  value found {s["value_found"]["mean"]:.3f}'
            f'  coverage {s["coverage"]["mean"]:.3f}'
            f'  length {s["length"]["mean"]:6.1f}  ends {s["reasons"]}')
  if args.out:
    with open(args.out, 'w') as f:
      json.dump(results, f, indent=1)


if __name__ == '__main__':
  main()
