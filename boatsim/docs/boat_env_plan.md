# Plan: BoatSim gym environment for DreamerV3

Builds on [dreamer_boat_sim_handoff.md](../../../lara-notes/dreamer_boat_sim_handoff.md) (in `lara-notes`, outside the repo):
a top-down boat that moves over a seafloor map, sees only the patch under it, and gets
rewarded for seeing valuable seafloor it has not seen before.

Maps come from a **map source** (§5 Maps), so the simulator does not depend on any one dataset or
data pipeline. A source hands the simulator four things per map: an rgb image, a mapped mask, a
value layer and metres per pixel. Three kinds exist: `procedural` (placeholder maps generated in
memory, the default while the data pipeline is being changed), `folder` (processed map folders from
any pipeline, [boat_data_pipeline_plan.md](boat_data_pipeline_plan.md) §5), and your own
`module:Class` for a new dataset. The simulator never reads raw data.

Written 22 Dec 2026, against the DreamerV3 checkout at `~/landauro/dreamerv3` (commit `e01491f`).

**Status (22 Dec 2026): milestones 0–4 built and tested on placeholder maps; baseline and play tools
built (§9).** Lara asked for the simulator to go ahead while she changes datasets, with the data
behind a placeholder interface. Physical values that should come from the data are still
placeholders (§1c).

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
| Terminal vs time-out | `info['is_terminal'] = True` only when the battery is empty or the boat crosses the hard boundary (with `world.boundary_mode: terminate`) | The adapter reads this key; a step-limit timeout stays `is_last` only, so Dreamer does not treat it as a real ending |
| Core logic | Plain Python/numpy modules; only `env.py` knows about gym | Switching to Gymnasium later is ~10 lines; Gazebo/RoboRAN can replace `dynamics.py` |
| Coverage map frame | Global, north-up, whole survey area | Matches GPS frame; egocentric is an option to test later |
| Where maps come from | A map source chosen by `maps.source` in `env.yaml`: `procedural` (in-memory placeholder), `folder` (processed map folders) or `module:Class` (your own). Replaces the earlier `dataset:` key (22 Dec 2026) | The simulator works before any dataset is processed, and a new dataset needs one small class, not simulator changes |
| Train vs eval maps | Training envs use the `train` split, DreamerV3's eval envs the `eval` split (held-out reef area) | Measures generalisation to unseen reefs, as the handoff requires |
| Hyperparameters | In YAML files only (§1b); the code has no numbers of its own | So experiments change a file, not code |
| Training machine | This machine's RTX 3090 (24 GB), confirmed by Lara 22 Dec 2026 | Sets the first guesses for model size, `envs` and `train_ratio` in the `boat` block (§6) |
| "Coral observed" reward | m² of coral seen, weighted by `reward.area_weight` (§5 Reward) | Decided 22 Dec 2026. A reward for distinct reef patches was considered and parked until the data has been looked at (§11) |
| Reverse | No reverse. Action −1 = zero thrust, so the boat slows to a stop and can stay stopped; how fast it slows is `dynamics.tau_brake_s` | A survey boat does not back up over the reef, but it must be able to stop |
| jax version | Keep the venv's 0.4.30 (`requirements.txt` pins 0.4.33) unless something breaks | Agreed 22 Dec 2026 |
| GPS noise | Independent noise each step in the first version | Agreed 22 Dec 2026; a slowly drifting error is added only if the log's scatter shows it is needed (§10) |
| Footprint | Fixed 4 m for now; replaced by a value from measured depth once the data is analysed (§1c, §11) | Agreed 22 Dec 2026 |
| Hard boundary | `world.boundary_mode`: `terminate` (default) or `clamp` (option) | Decided 22 Dec 2026. Both are cheap to build; the difference is in §5 Battery and episode end |

## 1b. Hyperparameter files

| File | Holds | Change it with |
|---|---|---|
| `dreamerv3/boatsim/configs/env.yaml` | Everything about the simulated survey: which dataset, survey window, camera, dynamics, sensors, coverage, reward, battery, episode length, baselines, debug render | Copy it, edit, run with `--env.boat.env_config my_env.yaml` |
| `dreamerv3/boatsim/configs/data.yaml` | Everything about building maps: paths, flights and splits, every processing stage, quality checks, value-layer method, boat footage, synthetic map generator. **The simulator does not read it**; only the data pipeline does | Copy it, edit, run `prepare --data-config my_data.yaml` |
| `dreamerv3/dreamerv3/configs.yaml`, block `boat` | DreamerV3 training: steps, number of envs, train ratio, model size, logging | `--configs boat size12m`, or any key on the command line, e.g. `--run.train_ratio 128` |

Rules:
- Every value in §5 and §7 has a key in `env.yaml`, given as `section.key` in the tables below.
- Values derived from others are computed, never stored in a file. One function,
  `config.derive()`, computes all of them from the primary settings (table below), so a number
  exists in exactly one place.
- `boatsim/config.py` loads `env.yaml` (and `data.yaml` only when a tool asks for it), and rejects
  combinations that cannot work, e.g. a coverage image size different from the camera size.
- Each DreamerV3 run writes the full simulator config to `<logdir>/boatsim/config.yaml`, plus
  `derived.yaml` with every derived value, so every result records the values it used.
- Every value in `env.yaml` carries a source tag in its comment, so it is clear which numbers are
  backed by data and which are not:

  | Tag | Meaning |
  |---|---|
  | `[data: ...]` | Computed from the AMP2026 dataset files (the data plan section is named) |
  | `[paper: ...]` | Stated in the AMP2026 paper, arXiv 2603.04225 (section named) |
  | `[handoff: ...]` | From `lara-notes/dreamer_boat_sim_handoff.md` |
  | `[estimate]` | Claude's estimate, not checked against data |
  | `[design]` | A choice about the task or the code, not a physical value |

  A comment `-> measure: ...` names the data that should replace a placeholder.

**Primary settings** (chosen, in a file) and **derived values** (computed by `config.derive()`):

| Derived value | Formula | With defaults | Used by |
|---|---|---|---|
| Camera resolution `camera_m_per_px` | `camera.footprint_m / camera.size_px` | 4 / 64 = 0.0625 m/px | map building (data pipeline), camera crop |
| Coverage image pixel | `world.area_m / coverage.obs_size_px` | 40 / 64 = 0.625 m | coverage image |
| Coverage grid size | `world.area_m / coverage.cell_m` | 320 × 320 cells | coverage |
| Cells per coverage pixel | `coverage pixel / coverage.cell_m` | 5 × 5 | coverage image (block average) |
| Map pixels per cell | `coverage.cell_m / camera_m_per_px` | 2 × 2 | value per cell |
| Cells per footprint | `(camera.footprint_m / coverage.cell_m)²` | 32² = 1024 | reward normalisation |
| Area seeable on one battery | `max_speed · dt_s · steps at full speed · footprint_m`, as a fraction of `area_m²` | ≈ 75 % | warning when outside `battery.budget_warn_range` (see §5 battery) |
| Window raster margin `margin_px` | `(hard_boundary_m + footprint_m·√2/2) / camera_m_per_px`, rounded up, + 1 | 127 px | window raster size (area + margin each side = 894 px) |

Checks in `config.py` (a run stops with a message naming the keys involved):
- `coverage.obs_size_px == camera.size_px` (DreamerV3 stacks the two images).
- Cells per coverage pixel, map pixels per cell and footprint ÷ `cell_m` are whole numbers.
- Every map loaded has `m_per_px` equal to `camera_m_per_px` (within `maps.resolution_tolerance`,
  1 %). If not, the error says the maps were built for another camera; with
  `maps.resolution_mismatch: resample` the map is resized once on load instead.

## 1c. Placeholders waiting for data

The simulator can be built and trained on synthetic maps with the values below. Each is a
placeholder until the data analysis gives a measured value. Values not listed here are `[design]`
choices (time step, battery, reward weights, episode length, coverage and render settings) and do
not come from data.

| Key (`env.yaml`) | Placeholder | Source of the placeholder | Data that should replace it |
|---|---|---|---|
| `camera.footprint_m` | 4.0 m (kept as default, agreed 22 Dec 2026) | [handoff] "about 4 × 4 m of seafloor". The real footprint is unknown: [paper §IV-B3/B4] the hull camera has a 155° field of view (in air); [paper §IV-A] reef ≤ 10 m deep; [estimate] footprint ≈ 2 × depth | Depth along the boat track from paired views (data plan U2, step B6). Changing it means rebuilding the maps (§1b) |
| `camera.degrade.*` | all off / zero | [estimate] | Statistics of real boat frames (data plan U1) |
| `dynamics.max_speed` | 1.5 m/s | [data: `Boat_GNSS_Data.xlsx`, data plan §13.1] median 0.65, 90th percentile 1.04 m/s on one 18-min track; 1.5 is [design] headroom | Already supported; more tracks would confirm |
| `dynamics.max_turn_rate` | 0.5 rad/s | [estimate] | Yaw rate in `Boat_IMU_data.xlsx` (not opened yet) |
| `dynamics.tau_speed_s`, `tau_turn_s` | 2 s | [estimate]; [handoff] only says "slight lag" | Speed and turn changes in the GNSS/IMU logs (needs the commands, if logged) |
| `dynamics.tau_brake_s` | 2 s | [estimate], same as `tau_speed_s` until measured | Fastest speed drops in `Boat_GNSS_Data.xlsx` (speed alone is enough, no commands needed) |
| `dynamics.current_max`, `current_noise` | 0.1, 0.02 m/s | [estimate]; the paper gives no current data | GNSS drift while the boat idles, if any |
| `sensors.gps_noise_m` | 0.7 m | [data: `Boat_GNSS_Data.xlsx`, data plan §13.1] receiver-reported horizontal σ per axis, median 0.71 m (p10 0.59, p90 0.80) over 43,072 fixes; plain GPS fix, no RTK. The paper states no accuracy | Already from data; it is the receiver's own estimate, so check against the scatter along straight runs |
| `sensors.heading_noise_rad`, `speed_noise`, `turn_noise` | 0.03 rad, 0.05 m/s, 0.02 rad/s | [estimate] | GNSS/IMU logs |
| `world.area_m` | 40 m | [design], sized to fit inside most flights (41–333 × 18–199 m) [data: data plan §2] | Mapped area of each built map (`meta.yaml`) |
| `world.min_mapped_frac` | 0.5 | [estimate] | Shape of each built map's mask |
| `world.outside_rgb` | dark water `[8, 24, 32]` | [estimate] | Deep-water pixels in the drone maps |

The simulator also needs the maps themselves (`rgb`, `mask`, `value`, `m_per_px`). Until the new
data pipeline exists they come from the `procedural` source (§5 Maps), whose generator settings are
`[design]` values copied from `data.yaml → datasets.synthetic`.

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
│   ├── config.py               loads and checks env.yaml; derive() computes derived values
│   ├── world.py                WorldMap: the map contract; from_arrays(), load/save a map folder
│   ├── sources/                map sources: the only code that knows where maps come from
│   │   ├── __init__.py         MapSource base, registry, missing-value and resolution rules
│   │   ├── procedural.py       placeholder maps generated in memory
│   │   ├── folder.py           processed map folders from any pipeline
│   │   └── template.py         skeleton to copy for a new dataset
│   ├── data/                   builds map folders; see boat_data_pipeline_plan.md (being changed)
│   ├── maps.py                 map cache, picks and resamples a survey window per episode
│   ├── dynamics.py             Kinematic model; interface for Gazebo later
│   ├── camera.py               rotated 64×64 crop + degrade() hook (off until tuned: camera.degrade.enabled)
│   ├── sensors.py              GPS, compass, speed, battery readings with noise
│   ├── coverage.py             fine seen-grid, newly-seen cells, 64×64 coverage image
│   ├── reward.py               coral area seen − energy − out-of-area
│   ├── env.py                  BoatEnv(gym.Env): wires everything, old gym API
│   ├── render.py               top-down debug view (map, path, footprint)
│   ├── tools/
│   │   ├── policies.py         random + lawnmower policies (observations only)
│   │   ├── baselines.py        runs them, same metrics as Dreamer
│   │   ├── play.py             scripted driving, saves a video
│   │   └── paired_views.py     real vs simulated views (data plan §13)
│   └── tests/                  pytest unit + smoke tests
└── embodied/envs/boat.py       ~10 lines: Boat(task, ...) -> FromGym(BoatEnv(...))
```

Edits to existing repo files: in `dreamerv3/main.py`, one line in the suite dict and a small
`make_eval_env` hook (§6); in `dreamerv3/configs.yaml`, the `env.boat` entry and the `boat` block.
One fix in `dreamerv3/agent.py` (`report`): the open-loop video loop reassigned `T`, which crashed
any task with two image observations (ours has `image` and `coverage`); the loop variable is now `L`.

## 4. Data flow per step

1. Agent action `a ∈ [-1,1]²` → `dynamics` maps to commanded speed and turn rate, applies lag,
   integrates pose, adds current drift.
2. `camera` crops the seafloor under the new pose, rotated so image-up = boat-forward.
3. `coverage` marks the grid cells inside the camera footprint; returns which ones are **new**.
4. `reward` sums the hidden value of the new cells (m² of coral) and subtracts energy and
   out-of-area penalties.
5. `sensors` produce noisy GPS / heading / speed; battery drains with speed.
6. `env` checks termination and returns obs, reward, done, info.

## 5. Specification (defaults from `env.yaml`)

### World
| Item | Default | Notes |
|---|---|---|
| Survey window (`world.area_m`) | 40 m × 40 m, cut from a processed map | Fits inside most AMP2026 flight maps; grow later (§1c) |
| Window must be mapped (`world.min_mapped_frac`) | ≥ 50 % | Unmapped parts count as outside the area. Placeholder (§1c) |
| Random rotation (`world.random_rotation`) | on | Policy cannot memorise compass directions |
| Map resolution | Derived: `camera.footprint_m / camera.size_px` = 0.0625 m/px (§1b) | 64 px camera = 4 m, as in handoff. Not set in any file |
| Outside area (`world.outside_rgb`) | Dark-water colour | What the camera sees past the edge. Placeholder (§1c) |
| Hard boundary (`world.hard_boundary_m`) | 5 m outside the area | A fence around the window. `world.boundary_mode: terminate` (default) ends the episode when the boat crosses it; `clamp` holds the boat at the fence and the episode goes on (see Battery and episode end) |

### Map sources (`sources/`)
The simulator only ever sees `WorldMap` objects: `rgb` (H×W×3 uint8, north up), `mapped` (H×W bool,
optional), `value` (H×W in 0–1, optional) and `m_per_px`. A map source lists map names per split
(`train`, `eval`) and loads a map by name. `maps.source` in `env.yaml` picks one:

| Source | Use | Settings |
|---|---|---|
| `procedural` (default now) | Placeholder maps generated in memory: textured sand, clustered blobs of live coral (value 1), dead coral and algae (0). Exact value layer. Train and eval maps use separate seeds | `maps.procedural` |
| `folder` | Map folders `<root>/<name>/` with `rgb.png`, `meta.yaml` (`m_per_px`), optional `mask.png` and value file, written by any pipeline (data plan §5) | `maps.folder` (`root`, glob `splits`, `value_file`) |
| `module:Class` | A new dataset: copy `sources/template.py`, fill in the four marked functions | `maps.custom` (passed to the class) |

Rules applied to every source: a map without a value layer gets `maps.missing_value` (`uniform` =
plain coverage, `zero`, or `error`); a map at another resolution is refused or resampled
(`maps.resolution_mismatch`); value is forced to 0 where unmapped.

### Maps and the survey window (`maps.py`)
- At reset: pick a map from the split at random, then a window of `world.area_m` at a random
  position and (if `world.random_rotation`) a random angle, with at least `world.min_mapped_frac`
  mapped seafloor. Up to `world.window_tries` tries, then another map.
- Keep at most `world.map_cache_size` maps in memory per environment process (AMP2026 maps are
  tens of MB each, and DreamerV3 runs several env processes).
- The window is resampled once per reset into a window-aligned raster at the camera resolution
  (area plus a margin that covers the fence and the footprint), so each step reads plain arrays.
- The map's value layer is averaged onto the coverage grid once per episode.
- All positions, GPS and heading are in the window frame (x right, y down, origin at the area's
  top-left corner; heading 0 = +x, positive = clockwise on screen), so a rotated window gives no
  fixed compass direction.

### Camera (`camera.py`)
| Item | Default | Notes |
|---|---|---|
| Image (`camera.size_px`) | 64 × 64 × 3, body frame (image-up = boat-forward) | [design] DreamerV3's usual image size |
| Footprint (`camera.footprint_m`) | 4 m × 4 m, fixed for every episode | Placeholder (§1c): a simulator choice, not the real boat's footprint, which is unknown |
| Degrade (`camera.degrade.*`) | Off | Placeholder (§1c); tuned against boat footage later |

The crop reads the map 1:1 (map resolution = footprint ÷ size_px, §1b) and fills unmapped or
outside points with `world.outside_rgb`. It uses the true pose, not the noisy GPS.

### Synthetic maps (`procedural` source, settings in `env.yaml` → `maps.procedural`)
Used as the first sanity check that DreamerV3 learns at all. Generated in memory (≈ 0.2 s per
72 m map), so no data pipeline is needed.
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
| Speed range (`dynamics.min_speed`, `max_speed`) | 0 … 1.5 m/s (−1 → 0, +1 → max; no reverse). Recorded boat: median 0.65, 90th percentile 1.04 m/s (data plan §13.1) |
| Stopping | Action −1 commands zero speed: the boat slows with lag `tau_brake_s` and then stays put, apart from the current's drift. So the agent can stop whenever it wants |
| Turn rate (`dynamics.max_turn_rate`) | ±0.5 rad/s. Placeholder (§1c) |
| Time step (`dynamics.dt_s`) | 1.0 s |
| Lag (`dynamics.tau_speed_s`, `tau_brake_s`, `tau_turn_s`) | First-order. Speed uses `tau_speed_s` when speeding up and `tau_brake_s` when slowing down; turn rate uses `tau_turn_s`. All 2 s. Placeholders (§1c) |
| Drift (`dynamics.current_max`, `current_noise`) | Constant current per episode, 0–0.1 m/s random direction, plus 0.02 m/s noise per step. Placeholder (§1c) |

Interface: `reset(pose, rng)`, `step(cmd, dt) -> pose, velocity`. Gazebo/ArduPilot later
implements the same interface.

### Observations (dict, flattened by `FromGym`)
| Key | Shape / dtype | Content | Goes to |
|---|---|---|---|
| `image` | 64×64×3 uint8 | Camera crop, body frame | CNN |
| `coverage` | 64×64×3 uint8 | ch0 seen mask, ch1 boat position + heading tick, ch2 survey-area mask | CNN (stacked with `image`) |
| `gps` | (2,) float32 | Noisy position, normalised to [−1, 1] over the window, σ = `sensors.gps_noise_m` (0.7 m per axis, from the boat's GNSS log, §1c) | MLP |
| `heading` | (2,) float32 | sin, cos of noisy compass heading (`sensors.heading_noise_rad`) | MLP |
| `velocity` | (2,) float32 | Measured speed, turn rate, normalised (`sensors.speed_noise`, `turn_noise`) | MLP |
| `battery` | (1,) float32 | Fraction remaining | MLP |
| `log/coverage` | () float32 | Fraction of area seen so far | logs only |
| `log/value_found` | () float32 | Fraction of total map value seen so far | logs only |
| `log/energy` | () float32 | Energy used this step | logs only |
| `log/outside` | () float32 | 1 if outside the area | logs only |

### Coverage (`coverage.py`)
- Fine grid at `coverage.cell_m` = 0.125 m (320×320 cells for a 40 m window). A cell counts as seen when its centre falls in
  the rotated 4×4 m footprint (32×32 cells when axis-aligned).
- Value per cell = mean of the value layer over the cell (2×2 map pixels at 0.0625 m/px), precomputed at reset.
- Observation image = fine grid block-averaged to 64×64: each pixel is the mean of a 5×5 block of cells
  (1 px = 0.625 m), so ch0 holds the fraction of that pixel already seen, not just 0/1.
- Grid size, block size and cells per footprint are computed from `world.area_m`, `coverage.cell_m`,
  `coverage.obs_size_px`, the camera footprint and the map resolution; `config.py` rejects a `cell_m`
  that does not divide the obs pixel size, the footprint and the map pixel size into whole numbers.
- `cell_m` changes only the precision of coverage and the coverage image, not the reward scale:
  the reward divides by cells per footprint (see Reward).

### Reward (`reward.py`)
```
r = area_weight    * Σ value(new cells) / cells_per_footprint       m² of coral seen
  − energy_weight  * ( (v/v_max)² + turn_energy_share·|ω/ω_max| )
  − outside_penalty * outside_area
  − exit_penalty    * crossed_hard_boundary                         (boundary_mode: terminate)
```
| Key (`reward.`) | Default | Effect |
|---|---|---|
| `area_weight` | 1.0 | ≈ +1 for a footprint (16 m²) of all-new coral |
| `energy_weight` | 0.01 | Small; mainly breaks ties |
| `turn_energy_share` | 0.2 | Turning at full rate costs 20 % of full speed |
| `outside_penalty` | 0.1 per step | Discourages leaving |
| `exit_penalty` | 5 | One-off, with termination; unused with `boundary_mode: clamp` |

"Coral" means whatever the map's value layer marks as valuable (0 to 1 per pixel). AMP2026 has no
coral labels, so for real maps the data pipeline makes this layer (data plan §6; which method is
open question 1 in §10). Synthetic maps come with an exact value layer.

The value layer is never in the observation. Dreamer learns to predict `r` from images.

### Battery and episode end
| Item | Default |
|---|---|
| Drain per step (`battery.idle_drain`, `battery.speed_drain`) | `0.0005 + 0.0045·(v/v_max)²` (≈ 200 steps at full speed, 2000 idle) |
| Step limit (`episode.max_steps`) | 1000 |
| Battery empty | `done=True`, `is_terminal=True` |
| Crossed hard boundary (`boundary_mode: terminate`) | `done=True`, `is_terminal=True` |
| Reached hard boundary (`boundary_mode: clamp`) | Boat held at the fence, episode goes on |
| Step limit | `done=True`, `is_terminal=False` |

Rough budget: at 1.5 m/s for ~200 steps the boat travels ~300 m × 4 m ≈ 1200 m², about 75 % of
the 1600 m² window. That is deliberately less than full coverage, so choosing where to go
matters and a lawnmower cannot simply see everything. (The earlier 64 m area used
`speed_drain` 0.0015; it was raised when the window shrank to 40 m to keep the same ratio.
`config.derive()` recomputes this fraction for every run and warns when it leaves 50–95 %.)

### Randomised each episode
Map, window position and rotation, start position (at least `world.start_margin_m` inside the
window, on mapped seafloor), start heading, current.

## 6. DreamerV3 integration

`embodied/envs/boat.py`
```python
def Boat(task, env_config=None, data_config=None, seed=None, split='train', logdir=None):
  cfg = load_config(env_config or None, data_config or None)  # task ignored; maps.source in env.yaml
  if logdir:                                                  # records the run's settings once
    _save_config(cfg, pathlib.Path(str(logdir)).parent / 'boatsim')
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
    boat: {use_seed: True, use_logdir: True, env_config: boatsim/configs/env.yaml, data_config: ''}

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
Training runs on this machine's RTX 3090 (24 GB), confirmed 22 Dec 2026. Model size, envs and
train ratio are first guesses for it; tune them in the `boat` block.
Use `--script train_eval` to get eval scores on the held-out area during training.

## 7. Baselines and metrics

Same env, same seeds, same battery:
- **Random**: uniform actions.
- **Lawnmower**: straight lanes `baselines.lawnmower.lane_spacing_frac` × `camera.footprint_m` apart (4 m by default), turning at the area edge. Strong on raw coverage.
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
| Reward | Sum of area reward over an episode ≤ total map value; revisiting gives 0 |
| Dynamics | Zero action → only drift; full forward for 10 s travels ≈ expected distance; action −1 from full speed slows with `tau_brake_s` and never goes negative |
| Termination | Battery and boundary (`terminate`) set `is_terminal`; step limit does not. With `clamp` the boat never passes the fence and the episode does not end there |
| Determinism | Same seed → identical episode |
| Spaces | Wrap with `FromGym` + `embodied.wrappers.CheckSpaces`; run 1000 random steps |
| Speed | > 1000 env steps/s on one CPU core (env must not bottleneck training) |
| Smoke | `--configs boat debug` runs a few hundred steps without error |

## 9. Milestones

| # | Deliverable | Done when |
|---|---|---|
| 0 | ~~Add `gym==0.26.2` and `pytest` to `.venv`~~ | Done 22 Dec 2026 |
| 1 | ~~`world.py`, `maps.py`, `render.py`, map sources with in-memory `procedural` maps~~ | Done 22 Dec 2026 |
| 2 | ~~`dynamics.py`, `camera.py`, `sensors.py`, `tools/play.py`~~ | Done 22 Dec 2026 (`python -m boatsim.tools.play --out play.mp4`) |
| 3 | ~~`coverage.py`, `reward.py`, `env.py`~~ | Done 22 Dec 2026: §8 tests plus map-source tests, 24 pass (`python -m pytest boatsim/tests`) |
| 4 | ~~`embodied/envs/boat.py`, `main.py`, `configs.yaml`~~ | Done 22 Dec 2026: `--configs boat debug` runs 400 steps; open-loop report builds (look at it in the scope viewer on a real run) |
| 5 | ~~`baselines.py`~~ | Done 22 Dec 2026 on `procedural` eval maps, 100 episodes each (table below) |
| 6 | First Dreamer run | Learning curve clearly above random; compare with lawnmower on value found |
| 7 | Ablations | Without `coverage` obs; without GPS; egocentric vs global coverage |
| 8 | Replace placeholders (§1c) after the data analysis | Every `[estimate]` in §1c has a measured value, or a written reason to keep it |

Baselines on `procedural` eval maps, 100 episodes each, default `env.yaml` (22 Dec 2026):

| Policy | Return | Value found | Coverage | Length | Ends |
|---|---|---|---|---|---|
| Random | −6.92 ± 2.21 | 0.110 | 0.089 | 58 | fence 100 % |
| Lawnmower | −5.52 ± 5.36 | 0.717 | 0.673 | 281 | battery 100 % |

Reward parts per lawnmower episode (30-episode check): coral area +3.1, energy −2.1, outside or
unmapped −4.8. On these placeholder maps coral is about 4 % of a window, so the costs outweigh the
coral reward, and energy is more than a tie-breaker. Worth revisiting `reward.energy_weight`,
`reward.outside_penalty` and the placeholder coral density before the first Dreamer run.

Milestones 1–6 run on `procedural` maps first. Then switch `maps.source` to `folder` or to the new
dataset's own source once real maps exist, and repeat 5–6. Then tune the `degrade()` hook
(blur, turbidity, colour loss, glare, roll/pitch jitter) against real boat footage (data plan §13, BF2).

## 10. Open questions

1. **Which value layer for real maps** (data plan §12, decision 2). The reward pays for "m² of
   coral seen", but AMP2026 has no coral labels, so something must decide which pixels of a drone
   map count as coral. The options (data plan §6):
   - `uniform`: every mapped seafloor pixel counts. The task becomes plain coverage; good for a
     first end-to-end test of real maps.
   - `reef_color` (current default in `data.yaml`): pixels darker or browner than the turquoise sand
     count as reef. A crude rule that cannot tell live from dead coral.
   - `file`: you paint `value.png` by hand for a few maps. Most accurate, but manual work.

   Not needed until the switch to real maps (after milestone 6): synthetic maps have their coral
   built in. Decide once you have looked at the drone maps.

Resolved on 22 Dec 2026 (now in §1):
- GPU: training runs on this machine's RTX 3090.
- "Coral observed": m² of coral seen only. A patch reward is parked in §11.
- jax: keep 0.4.30.
- Reverse: none; action −1 = zero thrust, so the boat can stop; `dynamics.tau_brake_s` sets how fast.
- Hard boundary: `terminate` by default (the episode ends at the fence); `clamp` (the fence acts as
  a wall and the episode goes on) is an option in `world.boundary_mode`.
- GPS noise: independent per step for the first version. Check the log's scatter later to see
  whether a slowly drifting error is needed.
- Footprint: 4 m default, replaced from measured depth once the data is analysed (§11).

## 11. Deferred until the data is analysed

Discussed on 22 Dec 2026 and parked: whether they are worth it depends on what the data shows
about depth and footprint. None is part of the first version.

| Idea | What it does | Needs | Starts when |
|---|---|---|---|
| **Footprint randomisation** | Each episode picks a footprint in a range (e.g. 3–5 m) instead of a fixed 4 m, so the policy does not depend on one image scale. The window is resampled once per reset to `footprint / size_px` | The camera-independent master map (next row) | The measured depth range shows real footprints vary enough to matter |
| **Camera-independent master map** | `prepare` stores each map once at the finest resolution any footprint needs (`footprint min ÷ size_px`, plus a check against the drone's own resolution per flight); the simulator resamples the window at each reset and reads an uncompressed copy in a local cache (`/tmp`) | About 1.8× the map storage of today (≈ 1.2 GB at most for 15 flights at 4.69 cm/px) | Footprint randomisation is adopted, or the footprint changes often |
| **Footprint from depth, per step** | The view grows and shrinks with water depth along the path, like the real boat | A depth layer for every map, which AMP2026 does not have (paired views give depth only along the boat track) | A bathymetry source for the site is found |
| **Reward for distinct reef patches** | Adds a bonus each time a new reef patch is found, with its own weight next to `area_weight`. At reset, touching cells with value ≥ a threshold are grouped into patches (`scipy.ndimage.label`, in the venv); a patch pays once when a set fraction of it is seen. Rewards spreading out over many reefs, not only the biggest | A value layer with real separate patches (synthetic, `reef_color` or `file`; not `uniform`, where the whole map is one patch) and an idea of patch sizes | Lara has looked at the data and wants it (parked 22 Dec 2026) |
| **Tell the agent the footprint** | Adds the footprint to the observations | Footprint randomisation | As an ablation, after randomisation works |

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
    REW[Reward: coral area seen − energy − out of area]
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
