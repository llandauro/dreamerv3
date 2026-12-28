# BoatSim: surveying coral reefs with DreamerV3

This fork adds **BoatSim**, a lightweight top-down simulator in which a survey
boat with a downward camera, GPS and a limited battery explores a coral reef.
The boat is rewarded for each square metre of coral it sees for the first time.
The maps are built from real data in the Seatizen Atlas (Ifremer, CC BY 4.0):
drone orthophotos give the seafloor image, and a survey boat's frames and
echosounder over the same lagoons give the coral labels and the depth.

## Setup

Python 3.11 is recommended. The requirements include the BoatSim packages.

```sh
pip install -U -r requirements.txt
python -m pytest boatsim/tests   # uses generated maps; no download needed
```

Data and log paths default to `/var/tmp/landauro/...`. Change them for your
machine in `boatsim/configs/data.yaml` (`paths` and `cache_dir`),
`boatsim/configs/env.yaml` (`maps.folder.root`) and the `boat` block of
`dreamerv3/configs.yaml` (`logdir`).

## Build the maps, train and evaluate

The maps are not in this repository. The pipeline downloads the source data
from Zenodo, which takes several hours and many gigabytes for all sites.

```sh
# Build maps for one site, or leave out --sites for every eligible drone flight
python -m boatsim.data.prepare --sites REU-TROU-DEAU

# Random and lawnmower baselines on the evaluation maps
python -m boatsim.tools.baselines --split eval

# Train (needs the training sites listed in boatsim/configs/splits.yaml)
python dreamerv3/main.py --configs boat size12m --script train_eval --logdir LOGDIR

# Compare the trained agent with the baselines on the same survey windows
python -m boatsim.tools.eval_checkpoint LOGDIR --split eval/trou_deau --episodes 40
```

Add `lowmem` after `size12m` on machines with little RAM.

## First results

Trained on one lagoon (St-Leu) for one million steps and tested on another it
never saw (Trou d'Eau). Averages over the same 40 survey windows, from a single
training run:

| Policy | Coral found | Area covered |
|---|---|---|
| Random | 3% | 4% |
| Lawnmower, full speed | 37% | 37% |
| DreamerV3 | 47% | 46% |
| Lawnmower, half speed | 75% | 76% |

DreamerV3 beats the full-speed lawnmower by covering the area more efficiently,
not by seeking out coral. Because driving slowly saves battery, a half-speed
lawnmower finds more than either.

## Where things are

| Path | Contents |
|---|---|
| `boatsim/` | Simulator: dynamics, camera, sensors, coverage, reward |
| `boatsim/configs/` | All settings: simulator, data pipeline, train/eval sites |
| `boatsim/data/` | Pipeline from Seatizen data to simulator maps |
| `boatsim/tools/` | Baselines, checkpoint evaluation, episode videos |
| `embodied/envs/boat.py` | Connects BoatSim to DreamerV3 |
| [Data guide](boatsim/docs/README_data.md), [sites](boatsim/docs/data_sites.md) | Building maps, choosing sites, adding other data |
| [Simulator plan](boatsim/docs/boat_env_plan.md), [data plan](boatsim/docs/boat_data_pipeline_plan.md) | Design decisions and where each value comes from |
| [Simulator diagram](boatsim/docs/boat_env_architecture.html), [data diagram](boatsim/docs/boat_data_pipeline.html) | Download and open in a browser |

The original DreamerV3 README follows.

---

# Mastering Diverse Domains through World Models

A reimplementation of [DreamerV3][paper], a scalable and general reinforcement
learning algorithm that masters a wide range of applications with fixed
hyperparameters.

![DreamerV3 Tasks](https://user-images.githubusercontent.com/2111293/217647148-cbc522e2-61ad-4553-8e14-1ecdc8d9438b.gif)

If you find this code useful, please reference in your paper:

```
@article{hafner2025dreamerv3,
  title={Mastering diverse control tasks through world models},
  author={Hafner, Danijar and Pasukonis, Jurgis and Ba, Jimmy and Lillicrap, Timothy},
  journal={Nature},
  pages={1--7},
  year={2025},
  publisher={Nature Publishing Group}
}
```

To learn more:

- [Research paper][paper]
- [Project website][website]
- [Twitter summary][tweet]

## DreamerV3

DreamerV3 learns a world model from experiences and uses it to train an actor
critic policy from imagined trajectories. The world model encodes sensory
inputs into categorical representations and predicts future representations and
rewards given actions.

![DreamerV3 Method Diagram](https://user-images.githubusercontent.com/2111293/217355673-4abc0ce5-1a4b-4366-a08d-64754289d659.png)

DreamerV3 masters a wide range of domains with a fixed set of hyperparameters,
outperforming specialized methods. Removing the need for tuning reduces the
amount of expert knowledge and computational resources needed to apply
reinforcement learning.

![DreamerV3 Benchmark Scores](https://github.com/danijar/dreamerv3/assets/2111293/0fe8f1cf-6970-41ea-9efc-e2e2477e7861)

Due to its robustness, DreamerV3 shows favorable scaling properties. Notably,
using larger models consistently increases not only its final performance but
also its data-efficiency. Increasing the number of gradient steps further
increases data efficiency.

![DreamerV3 Scaling Behavior](https://user-images.githubusercontent.com/2111293/217356063-0cf06b17-89f0-4d5f-85a9-b583438c98dd.png)

# Instructions

The code has been tested on Linux and Mac and requires Python 3.11+.

## Docker

You can either use the provided `Dockerfile` that contains instructions or
follow the manual instructions below.

## Manual

Install [JAX][jax] and then the other dependencies:

```sh
pip install -U -r requirements.txt
```

Training script:

```sh
python dreamerv3/main.py \
  --logdir ~/logdir/dreamer/{timestamp} \
  --configs crafter \
  --run.train_ratio 32
```

To reproduce results, train on the desired task using the corresponding config,
such as `--configs atari --task atari_pong`.

View results:

```sh
pip install -U scope
python -m scope.viewer --basedir ~/logdir --port 8000
```

Scalar metrics are also writting as JSONL files.

# Tips

- All config options are listed in `dreamerv3/configs.yaml` and you can
  override them as flags from the command line.
- The `debug` config block reduces the network size, batch size, duration
  between logs, and so on for fast debugging (but does not learn a good model).
- By default, the code tries to run on GPU. You can switch to CPU or TPU using
  the `--jax.platform cpu` flag.
- You can use multiple config blocks that will override defaults in the
  order they are specified, for example `--configs crafter size50m`.
- By default, metrics are printed to the terminal, appended to a JSON lines
  file, and written as Scope summaries. Other outputs like WandB and
  TensorBoard can be enabled in the training script.
- If you get a `Too many leaves for PyTreeDef` error, it means you're
  reloading a checkpoint that is not compatible with the current config. This
  often happens when reusing an old logdir by accident.
- If you are getting CUDA errors, scroll up because the cause is often just an
  error that happened earlier, such as out of memory or incompatible JAX and
  CUDA versions. Try `--batch_size 1` to rule out an out of memory error.
- Many environments are included, some of which require installing additional
  packages. See the `Dockerfile` for reference.
- To continue stopped training runs, simply run the same command line again and
  make sure that the `--logdir` points to the same directory.

# Disclaimer

This repository contains a reimplementation of DreamerV3 based on the open
source DreamerV2 code base. It is unrelated to Google or DeepMind. The
implementation has been tested to reproduce the official results on a range of
environments.

[jax]: https://github.com/google/jax#pip-installation-gpu-cuda
[paper]: https://arxiv.org/pdf/2301.04104
[website]: https://danijar.com/dreamerv3
[tweet]: https://twitter.com/danijarh/status/1613161946223677441
