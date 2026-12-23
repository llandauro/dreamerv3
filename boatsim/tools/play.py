"""Drive the boat with a scripted policy and save a video (plan milestone 2).

Each frame: top-down debug view | camera image | coverage image.

  .venv/bin/python -m boatsim.tools.play --policy lawnmower --out play.mp4
"""

import argparse

import numpy as np
from PIL import Image

from boatsim.config import load_config
from boatsim.env import BoatEnv
from boatsim.tools.policies import POLICIES


def frame(env, obs):
  top = env.render()
  h = top.shape[0]
  side = [np.array(Image.fromarray(obs[k]).resize((h // 2, h // 2),
                                                  Image.NEAREST))
          for k in ('image', 'coverage')]
  return np.concatenate([top, np.concatenate(side, 0)], 1)


def save_video(frames, path, fps):
  if path.endswith('.gif'):
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)
    return
  import av
  with av.open(path, 'w') as out:
    stream = out.add_stream('libx264', rate=fps)
    stream.height, stream.width = frames[0].shape[:2]
    stream.pix_fmt = 'yuv420p'
    for f in frames:
      for packet in stream.encode(av.VideoFrame.from_ndarray(f, 'rgb24')):
        out.mux(packet)
    for packet in stream.encode():
      out.mux(packet)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--env-config', default=None)
  p.add_argument('--policy', default='lawnmower', choices=list(POLICIES))
  p.add_argument('--split', default='train', help='train, eval or eval/<set>')
  p.add_argument('--splits', default=None,
                 help='experiment in the splits file (default: its active one)')
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--steps', type=int, default=300)
  p.add_argument('--fps', type=int, default=15)
  p.add_argument('--out', default='play.mp4', help='.mp4 or .gif')
  args = p.parse_args()
  over = {'maps.folder.experiment': args.splits} if args.splits else None
  cfg = load_config(args.env_config, overrides=over)
  env = BoatEnv(cfg, seed=args.seed, split=args.split)
  policy = POLICIES[args.policy](cfg, np.random.default_rng(args.seed))
  obs = env.reset()
  policy.reset(obs)
  frames, ret = [frame(env, obs)], 0.0
  for _ in range(args.steps):
    obs, r, done, info = env.step(policy(obs))
    ret += r
    frames.append(frame(env, obs))
    if done:
      break
  save_video(frames, args.out, args.fps)
  print(f'{len(frames)} frames -> {args.out}; return {ret:.2f}, '
        f'value found {obs["log"]["value_found"]:.3f}, '
        f'coverage {obs["log"]["coverage"]:.3f}, end {info["reason"]}')


if __name__ == '__main__':
  main()
