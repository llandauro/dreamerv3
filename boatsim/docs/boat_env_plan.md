# Plan: BoatSim gym environment for DreamerV3

Builds on [dreamer_boat_sim_handoff.md](../../../lara-notes/dreamer_boat_sim_handoff.md) (in `lara-notes`, outside the repo):
a top-down boat that moves over a seafloor map, sees only the patch under it, and gets
rewarded for seeing valuable seafloor it has not seen before.

Maps come from the data pipeline ([boat_data_pipeline_plan.md](boat_data_pipeline_plan.md)) as
processed map folders. The default is real reef maps built from AMP2026 drone videos. Synthetic maps
use the same folder format and serve as the first sanity check (handoff build step 1). The
simulator never reads raw data.

Written 22 Dec 2026, against the DreamerV3 checkout at `~/landauro/dreamerv3` (commit `e01491f`).

Architecture diagram:
- Online page: https://claude.ai/artifact/3Ax12yP6XjChkGUJxjciD9 (private to you until you share it)
- Local copy: [boat_env_architecture.html](boat_env_architecture.html) in this folder (open it in a browser)
- Text version: the Mermaid diagram at the end of this file

The data pipeline's diagram is at https://claude.ai/artifact/Dw871mSh4Cd6iUbrFF5z6r.

**Every number in this plan is a default, not a constant.** It lives in a hyperparameter file
(§1b), and the code reads it from there. To experiment, change the file, not the code.

---

## 1. Decisions taken

| Decision | Choice | Why |
|---|---|---|
| Environment API | Old `gym` API: `reset() -> obs`, `step() -> (obs, reward, done, info)` | Works with the repo's existing adapter `embodied/envs/from_gym.py` unchanged |
| How the env reaches the adapter | Pass a `BoatEnv` **instance** to `FromGym`, never `gym.make` | `gym.make` in gym 0.26 wraps envs with checkers that enforce the new API. Passing the instance means `gym` is only used for `gym.spaces`, so any version installs |
| gym version | `gym==0.26.2` (last release, installs cleanly on Python 3.11) | Only `gym.spaces` is used, see above |
| Terminal vs time-out | `info['is_terminal'] = True` only when the battery is empty or the boat leaves the hard boundary | The adapter reads this key; a step-limit timeout stays `is_last` only, so Dreamer does not treat it as a real ending |
| Core logic | Plain Python/numpy modules; only `env.py` knows about gym | Switching to Gymnasium later is ~10 lines; Gazebo/RoboRAN can replace `dynamics.py` |
| Coverage map frame | Global, north-up, whole survey area | Matches GPS frame; egocentric is an option to test later |
| Where maps come from | Processed map folders (`rgb.png`, `mask.png`, `value.png`, `meta.yaml`) listed per split; `dataset:` in `env.yaml` picks `amp2026`, `synthetic` or `folder` | One loader for every dataset; data processing stays separate |
| Train vs eval maps | Training envs use the `train` split, DreamerV3's eval envs the `eval` split (held-out reef area) | Measures generalisation to unseen reefs, as the handoff requires |
| Hyperparameters | In YAML files only (§1b); the code has no numbers of its own | So experiments change a file, not code |

## 1b. Hyperparameter files

| File | Holds | Change it with |
|---|---|---|
| `dreamerv3/boatsim/configs/env.yaml` | Everything about the simulated survey: which dataset, survey window, camera, dynamics, sensors, coverage, reward, battery, episode length, baselines, debug render | Copy it, edit, run with `--env.boat.env_config my_env.yaml` |
| `dreamerv3/boatsim/configs/data.yaml` | Everything about building maps: paths, flights and splits, every processing stage, quality checks, value-layer method, boat footage, synthetic map generator | Copy it, edit, run `prepare --data-config my_data.yaml`; pass `--env.boat.data_config my_data.yaml` to DreamerV3 too |
| `dreamerv3/dreamerv3/configs.yaml`, block `boat` | DreamerV3 training: steps, number of envs, train ratio, model size, logging | `--configs boat size12m`, or any key on the command line, e.g. `--run.train_ratio 128` |

Rules:
- Every value in §5 and §7 has a key in `env.yaml`, given as `section.key` in the tables below.
- Values derived from others (for example map pixels = area ÷ resolution) are computed, not stored.
- `boatsim/config.py` loads `env.yaml` + `data.yaml`, merges them, and rejects combinations that
  cannot work, e.g. a coverage image size different from the camera size.
- Each run copies both files into its log folder, so every result records the values it used.

## 2. Facts from the repo that shape the design

- **Image keys are stacked along channels** (`dreamerv3/rssm.py:226-230`). Every `uint8` observation
  with 3 dims goes to the CNN and they are concatenated, so **all images must be the same H×W**.
  The coverage map must therefore also be 64×64.
- **Vector keys** (≤ 2 dims) go to the MLP encoder (`rssm.py:195`).
- **`log/...` keys** are dropped from the agent's inputs (`main.py:130`) and logged per episode as
  avg / max / sum (`embodied/run/train.py:41-45`). They must be scalars (`ndim == 0`) and present
  in every step.
- **Continuous actions** get `NormalizeAction` + `ClipAction` (`main.py:wrap_env`), so a
  `Box(-1, 1, (2,))` action space is the simplest choice.
- **Suite registration** is a dict in `make_env` (`main.py:213-234`); task string is
  `<suite>_<task>`, e.g. `boat_survey`. Per-suite kwargs come from `configs.yaml: env.<suite>`.
- README says **Python 3.11+**. The repo's uv env `dreamerv3/.venv` is Python 3.11.18 and works:
  `import dreamerv3, embodied` succeeds and JAX 0.4.30 sees the GPU (RTX 3090, 24 GB). `gym==0.26.2`
  and `pytest` are installed (22 Dec 2026). Note `requirements.txt` pins `jax==0.4.33`; the venv has 0.4.30.
- **Eval environments** are built by the same `make_env` as training ones (`main.py:77-104`), so
  a small hook is needed to give them the `eval` split (§6).

## 3. File layout

```
dreamerv3/                      (repo root)
├── boatsim/                    new package, no DreamerV3 imports
│   ├── __init__.py
│   ├── docs/                   the two plans and their diagram pages
│   ├── configs/
│   │   ├── env.yaml            simulator hyperparameters (§1b)
│   │   └── data.yaml           data processing hyperparameters (§1b)
│   ├── config.py               loads and checks the two YAML files
│   ├── world.py                WorldMap: load/save a processed map folder
│   ├── data/                   builds map folders (incl. synthetic); see boat_data_pipeline_plan.md
│   ├── maps.py                 lists map folders per split, caches maps, picks a window per episode
│   ├── dynamics.py             Kinematic model; interface for Gazebo later
│   ├── camera.py               rotated 64×64 crop + degrade() hook (off until tuned: camera.degrade.enabled)
│   ├── sensors.py              GPS, compass, speed, battery readings with noise
│   ├── coverage.py             fine seen-grid, newly-seen cells, 64×64 coverage image
│   ├── reward.py               value gain − energy − out-of-area
│   ├── env.py                  BoatEnv(gym.Env): wires everything, old gym API
│   ├── render.py               top-down debug view (map, path, footprint)
│   ├── tools/
│   │   ├── baselines.py        random + lawnmower policies, same metrics as Dreamer
│   │   ├── play.py             scripted driving, saves a video
│   │   └── paired_views.py     real vs simulated views (data plan §13)
│   └── tests/                  pytest unit + smoke tests
└── embodied/envs/boat.py       ~10 lines: Boat(task, ...) -> FromGym(BoatEnv(...))
```

Edits to existing repo files: in `dreamerv3/main.py`, one line in the suite dict and a small
`make_eval_env` hook (§6); in `dreamerv3/configs.yaml`, the `env.boat` entry and the `boat` block.
Nothing else in DreamerV3 changes.

## 4. Data flow per step

1. Agent action `a ∈ [-1,1]²` → `dynamics` maps to commanded speed and turn rate, applies lag,
   integrates pose, adds current drift.
2. `camera` crops the seafloor under the new pose, rotated so image-up = boat-forward.
3. `coverage` marks the grid cells inside the camera footprint; returns which ones are **new**.
4. `reward` sums the hidden value of the new cells, subtracts energy and out-of-area penalties.
5. `sensors` produce noisy GPS / heading / speed; battery drains with speed.
6. `env` checks termination and returns obs, reward, done, info.

## 5. Specification (defaults from `env.yaml`)

### World
| Item | Default | Notes |
|---|---|---|
| Survey window (`world.area_m`) | 40 m × 40 m, cut from a processed map | Fits inside most AMP2026 flight maps; grow later |
| Window must be mapped (`world.min_mapped_frac`) | ≥ 50 % | Unmapped parts count as outside the area |
| Random rotation (`world.random_rotation`) | on | Policy cannot memorise compass directions |
| Map resolution | 0.0625 m/px (set in `data.yaml`) | 64 px camera = 4 m, as in handoff |
| Outside area (`world.outside_rgb`) | Dark-water colour | What the camera sees past the edge |
| Hard boundary (`world.hard_boundary_m`) | 5 m outside the area | Beyond it: terminate |

### Maps and the survey window (`maps.py`)
- At reset: pick a map folder from the split at random, then a window of `world.area_m` at a random
  position and (if `world.random_rotation`) a random angle, with at least `world.min_mapped_frac`
  mapped seafloor. Up to `world.window_tries` tries, then another map.
- Keep at most `world.map_cache_size` maps in memory per environment process (AMP2026 maps are
  tens of MB each, and DreamerV3 runs several env processes).
- The map's value layer is averaged onto the coverage grid once per episode.

### Synthetic maps (built by the data pipeline, settings in `data.yaml` → `datasets.synthetic`)
Used with `dataset: synthetic` as the first sanity check that DreamerV3 learns at all.
- Sand background with multi-scale noise texture. **Texture matters**: flat colour gives the
  world model no cue that the boat is moving.
- Patch classes, placed as Poisson clusters so valuable areas are clumped:
  | Class | Look | Value |
  |---|---|---|
  | Live coral | Saturated blobs, several hues | 1.0 |
  | Dead coral / rubble | Pale grey-white blobs | 0.0 |
  | Algae | Green-brown blobs | 0.0 (distractor; later maybe 0.3) |
  | Sand | Background | 0.0 |
- A fixed set of maps is generated once (`maps.train`, `maps.eval`), from separate seed ranges
  (`seed`, `eval_seed_offset`); each episode picks one and a random window, like real maps.
- Difficulty knobs: cluster count, blob size, fraction of distractors.

### Action and dynamics (`dynamics.py`)
| Item | Default |
|---|---|
| Action | `Box(-1, 1, (2,))`: [forward speed, turn rate] |
| Speed range (`dynamics.min_speed`, `max_speed`) | 0 … 1.5 m/s (−1 → 0, +1 → max; no reverse). Recorded BlueBoat: median 0.65, 90th percentile 1.04 m/s |
| Turn rate (`dynamics.max_turn_rate`) | ±0.5 rad/s |
| Time step (`dynamics.dt_s`) | 1.0 s |
| Lag (`dynamics.tau_speed_s`, `tau_turn_s`) | First-order, τ = 2 s on speed and turn rate |
| Drift (`dynamics.current_max`, `current_noise`) | Constant current per episode, 0–0.1 m/s random direction, plus 0.02 m/s noise per step |

Interface: `reset(pose, rng)`, `step(cmd, dt) -> pose, velocity`. Gazebo/ArduPilot later
implements the same interface.

### Observations (dict, flattened by `FromGym`)
| Key | Shape / dtype | Content | Goes to |
|---|---|---|---|
| `image` | 64×64×3 uint8 | Camera crop, body frame | CNN |
| `coverage` | 64×64×3 uint8 | ch0 seen mask, ch1 boat position + heading tick, ch2 survey-area mask | CNN (stacked with `image`) |
| `gps` | (2,) float32 | Noisy position, normalised to [−1, 1] over the window, σ = `sensors.gps_noise_m` (0.3 m) | MLP |
| `heading` | (2,) float32 | sin, cos of noisy compass heading (`sensors.heading_noise_rad`) | MLP |
| `velocity` | (2,) float32 | Measured speed, turn rate, normalised (`sensors.speed_noise`, `turn_noise`) | MLP |
| `battery` | (1,) float32 | Fraction remaining | MLP |
| `log/coverage` | () float32 | Fraction of area seen so far | logs only |
| `log/value_found` | () float32 | Fraction of total map value seen so far | logs only |
| `log/energy` | () float32 | Energy used this step | logs only |
| `log/outside` | () float32 | 1 if outside the area | logs only |

### Coverage (`coverage.py`)
- Fine grid at `coverage.cell_m` = 0.5 m (80×80 cells for a 40 m window). A cell counts as seen when its centre falls in
  the rotated 4×4 m footprint.
- Value per cell = mean of the value layer over the cell, precomputed at reset.
- Observation image = fine grid downsampled to 64×64 (1 px = 1 m).

### Reward (`reward.py`)
```
r = value_weight   * Σ value(new cells) / cells_per_footprint      (value_mode: area)
  − energy_weight  * ( (v/v_max)² + turn_energy_share·|ω/ω_max| )
  − outside_penalty * outside_area
  − exit_penalty    * crossed_hard_boundary
```
| Key (`reward.`) | Default | Effect |
|---|---|---|
| `value_mode` | `area` | What "coral observed" counts: `area` (m² of coral seen) or `patches` (distinct reef patches found, using `patch_min_area_m2`, `patch_seen_frac`, `patch_reward`). **Decision pending** |
| `value_weight` | 1.0 | ≈ +1 for a footprint of all-new coral |
| `energy_weight` | 0.01 | Small; mainly breaks ties |
| `turn_energy_share` | 0.2 | Turning at full rate costs 20 % of full speed |
| `outside_penalty` | 0.1 per step | Discourages leaving |
| `exit_penalty` | 5 | One-off, with termination |

The value layer is never in the observation. Dreamer learns to predict `r` from images.

### Battery and episode end
| Item | Default |
|---|---|
| Drain per step (`battery.idle_drain`, `battery.speed_drain`) | `0.0005 + 0.0045·(v/v_max)²` (≈ 200 steps at full speed, 2000 idle) |
| Step limit (`episode.max_steps`) | 1000 |
| Battery empty | `done=True`, `is_terminal=True` |
| Left hard boundary | `done=True`, `is_terminal=True` |
| Step limit | `done=True`, `is_terminal=False` |

Rough budget: at 1.5 m/s for ~200 steps the boat travels ~300 m × 4 m ≈ 1200 m², about 75 % of
the 1600 m² window. That is deliberately less than full coverage, so choosing where to go
matters and a lawnmower cannot simply see everything. (The earlier 64 m area used
`speed_drain` 0.0015; it was raised when the window shrank to 40 m to keep the same ratio.
Recheck this whenever `world.area_m`, `camera.footprint_m` or `dynamics.max_speed` change.)

### Randomised each episode
Map, window position and rotation, start position (at least `world.start_margin_m` inside the
window, on mapped seafloor), start heading, current.

## 6. DreamerV3 integration

`embodied/envs/boat.py`
```python
from embodied.envs import from_gym

def Boat(task, env_config, data_config, seed=None, split='train'):
  from boatsim.config import load_config
  from boatsim.env import BoatEnv
  cfg = load_config(env_config, data_config)   # task is ignored; the dataset is set in env.yaml
  return from_gym.FromGym(BoatEnv(cfg, seed=seed, split=split))
```

`dreamerv3/main.py`, in the `ctor` dict:
```python
'boat': 'embodied.envs.boat:Boat',
```
and a hook so DreamerV3's eval envs (`train_eval`, `eval_only`, `parallel` scripts) use held-out maps:
```python
def make_eval_env(config, index):
  extra = {'split': 'eval'} if config.task.startswith('boat_') else {}
  return make_env(config, index, **extra)
```
with the eval `bind(make_env, config)` calls replaced by `bind(make_eval_env, config)`.

`dreamerv3/configs.yaml`
```yaml
  env:
    ...
    boat: {use_seed: True, env_config: boatsim/configs/env.yaml, data_config: boatsim/configs/data.yaml}

boat:                      # DreamerV3 training hyperparameters for BoatSim
  task: boat_survey
  run: {steps: 1e6, envs: 8, train_ratio: 256, eval_envs: 4}
```
Run:
```bash
python dreamerv3/main.py --configs boat debug --logdir ~/logdir/boat_debug   # smoke, CPU
python dreamerv3/main.py --configs boat size12m --logdir ~/logdir/boat_s12m  # first real run
```
`use_seed: True` makes `make_env` pass a different seed to each parallel env (`main.py:241`).
Model size, envs and train ratio are first guesses for the RTX 3090; tune them in the `boat` block.
Use `--script train_eval` to get eval scores on the held-out area during training.

## 7. Baselines and metrics

Same env, same seeds, same battery:
- **Random**: uniform actions.
- **Lawnmower**: straight lanes `baselines.lawnmower.lane_spacing_m` = 4 m apart, turning at the area edge. Strong on raw coverage.
- **Greedy-oracle** (optional, cheating): sees the value map; upper bound.
- PPO comes later (step 3 in the handoff), with a Gym wrapper around the same `BoatEnv`.

Report per episode: return, `log/value_found/max`, `log/coverage/max`, steps until battery
empty, and a top-down path image. The claim to test: **Dreamer finds more value than lawnmower
on a limited battery when value is clustered.**

## 8. Tests

| Test | Checks |
|---|---|
| Camera | Crop at known pose equals known pixels; rotation by 90° matches `np.rot90` |
| Coverage | Standing still gives zero new cells after the first step; total seen ≤ area |
| Reward | Sum of value reward over an episode ≤ total map value; revisiting gives 0 |
| Dynamics | Zero action → only drift; full forward for 10 s travels ≈ expected distance |
| Termination | Battery and boundary set `is_terminal`; step limit does not |
| Determinism | Same seed → identical episode |
| Spaces | Wrap with `FromGym` + `embodied.wrappers.CheckSpaces`; run 1000 random steps |
| Speed | > 1000 env steps/s on one CPU core (env must not bottleneck training) |
| Smoke | `--configs boat debug` runs a few hundred steps without error |

## 9. Milestones

| # | Deliverable | Done when |
|---|---|---|
| 0 | ~~Add `gym==0.26.2` and `pytest` to `.venv`~~ | Done 22 Dec 2026 |
| 1 | `world.py`, `maps.py`, `render.py`; synthetic maps built by the data pipeline (`prepare` with `dataset: synthetic`) | Windows cut from 10 maps look varied and textured; `render.py` images show them |
| 2 | `dynamics.py`, `camera.py`, `sensors.py` | `play.py` drives a boat and saves a video where the crop moves consistently with the path |
| 3 | `coverage.py`, `reward.py`, `env.py` | All unit tests in §8 pass |
| 4 | `embodied/envs/boat.py`, `main.py`, `configs.yaml` | Smoke test passes; open-loop video predictions appear in the scope viewer |
| 5 | `baselines.py` | Random and lawnmower numbers over `baselines.episodes` = 100 eval episodes |
| 6 | First Dreamer run | Learning curve clearly above random; compare with lawnmower on value found |
| 7 | Ablations | Without `coverage` obs; without GPS; egocentric vs global coverage |

Milestones 1–6 run on synthetic maps first. Then switch `dataset: amp2026` once the data
pipeline delivers real maps (its milestone D6) and repeat 5–6. Then tune the `degrade()` hook
(blur, turbidity, colour loss, glare, roll/pitch jitter) against real boat footage (data plan §13, BF2).

## 10. Open questions

1. **GPU** for training: this machine has an RTX 3090 (24 GB). Confirm that is where training runs; it sets model size, `envs` and `train_ratio`.
2. **What "coral observed" counts**: m² of coral seen (`reward.value_mode: area`, current default) or distinct reef patches found (`patches`).
   Which pixels have value at all is decided in the data plan (§6, decision 2).
3. **jax version**: venv has 0.4.30, `requirements.txt` pins 0.4.33. Leave as is unless something breaks.
4. Whether reverse speed should be allowed.
5. Whether to stop the episode at the hard boundary (current plan) or clamp the boat inside.

## Appendix: architecture (Mermaid)

```mermaid
flowchart LR
  subgraph DV3[DreamerV3]
    AG[Agent: world model + actor-critic]
    WR[wrap_env: NormalizeAction, CheckSpaces, ClipAction]
    FG[FromGym adapter]
    AG -- "action ∈ [-1,1]²" --> WR --> FG
  end
  subgraph BS[boatsim]
    ENV[BoatEnv old gym API]
    CFG[/env.yaml + data.yaml/]
    MAP[Map library maps.py: processed folders of the split]
    WM[(WorldMap window: rgb, value, mask)]
    DYN[Dynamics: kinematic + lag + drift]
    CAM[Camera: rotated 64x64 crop + degrade]
    SEN[Sensors: GPS, compass, speed, battery]
    COV[Coverage: seen grid + 64x64 image]
    REW[Reward: value − energy − out of area]
    MAP -- "reset: random map + window" --> WM
    CFG -. "every setting" .-> ENV
    ENV -- cmd --> DYN -- pose --> CAM
    WM -- rgb --> CAM
    DYN -- pose --> COV
    WM -- value --> REW
    COV -- new cells --> REW
    DYN -- pose, velocity --> SEN
  end
  FG -- "step(action)" --> ENV
  CAM -- image --> ENV
  COV -- coverage --> ENV
  SEN -- gps, heading, velocity, battery --> ENV
  REW -- reward --> ENV
  ENV -- "obs, reward, done, info{is_terminal}" --> FG
  FG -- "obs + is_first/is_last/is_terminal" --> AG
```
