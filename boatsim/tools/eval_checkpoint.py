"""Evaluate a DreamerV3 checkpoint against the random and lawnmower baselines.

  PYTHONPATH=. .venv/bin/python -m boatsim.tools.eval_checkpoint LOGDIR \
      [--split eval/trou_deau] [--episodes 40] [--out results.json]

Paired comparison: episode i of every policy resets with seed
baselines.seed + i (env.yaml), so all three policies survey the same windows
from the same start poses. Uses the run's own config.yaml (simulator config
path, model settings) and its latest checkpoint. Same per-episode metrics as
boatsim.tools.baselines (return, value_found, coverage, length, end reason).
The agent acts as in DreamerV3's eval episodes (agent.policy, mode='eval').
Default output: LOGDIR/eval/<split>_<episodes>eps.json.
"""

import argparse
import collections
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dreamerv3'))
sys.path.insert(0, str(ROOT))


def row(seed, ret, obs, env, info):
  return {'seed': seed, 'return': float(ret),
          'value_found': float(obs['log']['value_found']),
          'coverage': float(obs['log']['coverage']),
          'length': env.steps, 'reason': info['reason'], 'map': info['map']}


def run_baseline(cfg, name, split, episodes, base):
  from boatsim.env import BoatEnv
  from boatsim.tools.policies import POLICIES
  env = BoatEnv(cfg, seed=base, split=split)
  rows = []
  for i in range(episodes):
    policy = POLICIES[name](cfg, np.random.default_rng(base + 1 + i))
    obs = env.reset(seed=base + i)
    policy.reset(obs)
    ret, done, info = 0.0, False, {}
    while not done:
      obs, r, done, info = env.step(policy(obs))
      ret += r
    rows.append(row(base + i, ret, obs, env, info))
  return rows


def run_agent(config, cfg, ckpt, split, episodes, base):
  import elements
  from boatsim.env import BoatEnv
  from dreamerv3 import main as dmain
  agent = dmain.make_agent(config)
  cp = elements.Checkpoint()
  cp.agent = agent
  cp.load(str(ckpt), keys=['agent'])
  env = BoatEnv(cfg, seed=base, split=split)
  special = ('reward', 'is_first', 'is_last', 'is_terminal')
  keys = [k for k in agent.obs_space if k not in special]
  rows = []
  for i in range(episodes):
    carry = agent.init_policy(1)
    obs = env.reset(seed=base + i)
    reward, first, done, ret, info = 0.0, True, False, 0.0, {}
    while not done:
      batch = {k: np.asarray(obs[k])[None] for k in keys}
      batch['reward'] = np.array([reward], np.float32)
      batch['is_first'] = np.array([first])
      batch['is_last'] = np.array([False])
      batch['is_terminal'] = np.array([False])
      carry, act, _ = agent.policy(carry, batch, mode='eval')
      obs, reward, done, info = env.step(np.asarray(act['action'][0]))
      ret += reward
      first = False
    rows.append(row(base + i, ret, obs, env, info))
    print(f'dreamerv3 episode {i}: return {ret:.1f}, value found '
          f'{rows[-1]["value_found"]:.3f}', flush=True)
  return rows


def summarise(rows):
  out = {}
  for key in ('return', 'value_found', 'coverage', 'length'):
    vals = np.array([r[key] for r in rows], np.float64)
    out[key] = {'mean': float(vals.mean()), 'std': float(vals.std())}
  out['reasons'] = dict(collections.Counter(r['reason'] for r in rows))
  return out


def main():
  import elements
  import ruamel.yaml as yaml
  from boatsim.config import load_config
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('logdir')
  p.add_argument('--split', default='eval/trou_deau')
  p.add_argument('--episodes', type=int, default=40)
  p.add_argument('--out', default=None)
  args = p.parse_args()

  logdir = pathlib.Path(args.logdir)
  config = elements.Config(
      yaml.YAML(typ='safe').load((logdir / 'config.yaml').read_text()))
  # The agent may write to its logdir: keep the run's folder untouched.
  config = config.update(logdir=tempfile.mkdtemp(prefix='boat_eval_'))
  ckpt = logdir / 'ckpt' / (logdir / 'ckpt' / 'latest').read_text().strip()
  cfg = load_config(config.env.boat.env_config or None)
  base = int(cfg.baselines.seed)

  results = {'checkpoint': str(ckpt), 'split': args.split,
             'episodes': args.episodes, 'base_seed': base, 'policies': {}}
  for name in ('random', 'lawnmower'):
    results['policies'][name] = run_baseline(cfg, name, args.split,
                                             args.episodes, base)
  results['policies']['dreamerv3'] = run_agent(
      config, cfg, ckpt, args.split, args.episodes, base)

  out = pathlib.Path(args.out or logdir / 'eval' /
                     f'{args.split.replace("/", "_")}_{args.episodes}eps.json')
  out.parent.mkdir(parents=True, exist_ok=True)
  results['summary'] = {k: summarise(v) for k, v in results['policies'].items()}
  with open(out, 'w') as f:
    json.dump(results, f, indent=1)
  for name, s in results['summary'].items():
    print(f'{name:10s} return {s["return"]["mean"]:7.2f} ± {s["return"]["std"]:6.2f}'
          f'  value found {s["value_found"]["mean"]:.3f} ± {s["value_found"]["std"]:.3f}'
          f'  coverage {s["coverage"]["mean"]:.3f}  length {s["length"]["mean"]:6.1f}'
          f'  ends {s["reasons"]}')
  print('wrote', out)


if __name__ == '__main__':
  main()
