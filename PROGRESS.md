# BoatSim progress log

DreamerV3 agent on a simulated survey boat that explores coral reef maps (MSc thesis / COMP765).
Work happens on branch `boatsim-draft`, on top of upstream DreamerV3 `e01491f`.

Details live in the plans; this file only tracks what is done and what is next.

- Simulator plan: [boatsim/docs/boat_env_plan.md](boatsim/docs/boat_env_plan.md) (diagram: [boat_env_architecture.html](boatsim/docs/boat_env_architecture.html))
- Data plan (Seatizen): [boatsim/docs/boat_data_pipeline_plan.md](boatsim/docs/boat_data_pipeline_plan.md) (diagram: [boat_data_pipeline.html](boatsim/docs/boat_data_pipeline.html))
- Hyperparameters: [boatsim/configs/env.yaml](boatsim/configs/env.yaml), [boatsim/configs/data.yaml](boatsim/configs/data.yaml), `boat` block in [dreamerv3/configs.yaml](dreamerv3/configs.yaml)
- Starting point: `lara-notes/dreamer_boat_sim_handoff.md` (outside the repo)

---

## Where things stand (22 Dec 2026)

| Part | State |
|---|---|
| Simulator | Env plan milestones 0–5 done on placeholder (`procedural`) maps; committed `f4b97cb` |
| DreamerV3 wiring | `--configs boat debug` smoke run works (400 steps) |
| Data pipeline | Built (`boatsim/data/`, uncommitted); S1 over the whole Atlas; first flight (Trou d'Eau) built and loaded by the simulator; St-Leu building |
| First Dreamer run | Not started (env plan milestone 6) |

---

## Log

### 21–22 Dec 2026: direction and handoff
- Chose a custom lightweight top-down environment (no SLAM, GPS-like position, basic boat dynamics).
- Handoff notes written in `lara-notes/dreamer_boat_sim_handoff.md`.

### 22 Dec 2026, morning: plans (`5afb5db`)
- Wrote the simulator plan and the first data plan (AMP2026 drone videos + GPS), each with an
  architecture diagram, plus `env.yaml` and `data.yaml` holding every hyperparameter.
- Decisions taken (env plan §1):
  - train on this machine's RTX 3090;
  - reward = m² of coral seen (`reward.area_weight`); the distinct-patch reward is parked (env plan §11);
  - boundary: `terminate` by default, `clamp` as an option (`world.boundary_mode`);
  - no reverse, but action −1 = zero thrust so the boat can stop (`dynamics.tau_brake_s`);
  - keep jax 0.4.30;
  - independent GPS noise per step;
  - 4 m footprint until depth is measured.
- Every placeholder value tagged with its source (`[data]`, `[paper]`, `[handoff]`, `[estimate]`,
  `[design]`; env plan §1b–§1c).
- Venv: `.venv` (uv, Python 3.11.18), added `gym==0.26.2` and `pytest`.

### 22 Dec 2026, afternoon: simulator built (`f4b97cb`)
- `boatsim/`: dynamics (lag, braking, current), rotated camera crop, noisy sensors and battery,
  coverage grid + 64×64 coverage image, coral-area reward, `BoatEnv` (old gym API), top-down render.
- Map sources decouple the simulator from any dataset: `procedural` (in memory, default), `folder`
  (processed map folders) or your own `module:Class` (copy `boatsim/sources/template.py`).
  `env.yaml`'s `dataset:` key became `maps:`; the simulator no longer reads `data.yaml`.
- DreamerV3 integration: `embodied/envs/boat.py`, `boat` suite in `main.py`, `boat` block in
  `configs.yaml` (1e6 steps, 8 envs, train_ratio 256, 4 eval envs on held-out maps).
- Fixed an upstream bug in `dreamerv3/agent.py`: the report loop reassigned `T` and crashed with two
  image observations.
- Tools: `python -m boatsim.tools.play --out play.mp4`, `python -m boatsim.tools.baselines`.
- Tests: 24 pass (`python -m pytest boatsim/tests`).
- Baselines, 100 episodes on `procedural` eval maps:

  | Policy | Return | Value found | Coverage | Length |
  |---|---|---|---|---|
  | Random | −6.92 ± 2.21 | 0.110 | 0.089 | 58 (always hits the fence) |
  | Lawnmower | −5.52 ± 5.36 | 0.717 | 0.673 | 281 (always runs out of battery) |

- **Finding:** on placeholder maps the lawnmower's costs (energy −2.1, outside/unmapped −4.8)
  outweigh the coral reward (+3.1). Reward weights or placeholder coral density probably need
  revisiting before the first Dreamer run.

### 22 Dec 2026, evening: data source moved to Seatizen Atlas (uncommitted)
- AMP2026 turned out to have no coral labels. Its plan and config were parked,
  then deleted at Lara's request (data plan §15, decision 5).
- New data plan: drone orthophotos = rgb, boat (ASV) model scores = value layer, echosounder = depth.
  Train on St-Leu, evaluate on Trou d'Eau (split by site).
- Usable data counted (data plan §2c): 27.8 ha labelled across five sites, about 171 windows of
  40 m (≥ 50 % labelled); St-Leu 68, Trou d'Eau 28.
- Data checks (data plan §2b, images in [boatsim/docs/data_checks/](boatsim/docs/data_checks/)):
  - **C1 label accuracy:** done. Atlas 0/1 coral predictions: precision 1.00, recall 0.84 on
    165 human-labelled frames (only 2 sessions); score AUC 0.96. Raw scores give sand 0.1–0.3.
  - **C2 boat frames:** passed, seafloor views are sharp and straight down.
  - **C3 orthophoto:** passed for St-Leu flight `20231208_REU-ST-LEU_UAV-01_03`.
  - **C4 alignment:** passed for one pair: the boat's coral scores line up with the orthophoto at
    zero shift (within ±0.5 m).
  - C5–C7: done later that evening (next entry).
- `boatsim/data/srt.py` and `registration.py` were written for AMP2026 and are not needed for Seatizen (deleted 22 Dec 2026).

### 22 Dec 2026, late: simulator changes for Seatizen planned (env plan §12, not built)
- Measured the real boat from 177 Seatizen boat sessions: speed median 0.98 m/s (p99 1.41), turn
  rate p99 0.82 rad/s, depth under the boat about 0.4–3 m, coral in 24–55 % of frames.
  Scripts in [boatsim/docs/data_checks/](boatsim/docs/data_checks/).
- Lara decided: camera footprint follows depth (≈ 0.78 × depth, about 1 m instead of 4 m);
  unlabelled seafloor stays out of the maps; GPS noise 0.01 m (the corrected-GPS boat), already set in `env.yaml`.
- Data plan follows: maps at 1.5 cm/px with a depth layer, depth from each frame, 50–80 m tiles,
  `rgb.jpg`.

### 22 Dec 2026, night: data checks C5–C7 done (uncommitted)
Scripts, tables and images in [boatsim/docs/data_checks/](boatsim/docs/data_checks/); details in data plan §2b.
- **C5 orthophotos:** all 49 drone flights at the five sites have one (COG, EPSG:32740, 1.0–1.6 cm/px;
  one flight 2.1 cm/px). Only the header and smallest overviews were fetched (≈ 6 MB per flight).
  Real outlines replaced the old stand-in: 10 flights hold no boat frame; St-Leu and Trou d'Eau are
  fully covered; Hermitage drops to 6.8 ha. The `min_boat_frac: 0.25` rule would drop every flight
  over St-Leu's southern reef (data plan §15, decision 3).
- **C6 depth:** each frame's `GPSAltitude` is the raw echosounder range, the right value for the
  footprint. `Depth_corr` (the bathy raster) is the seafloor's elevation above the geoid, not a depth.
- **C7 footprint:** measured from consecutive boat frames + PPK GPS (78 pairs, 0.4–4.4 m deep):
  short side **0.86 × depth** (0.79–0.90), long side ≈ 1.39 × depth. Estimate was 0.78. Camera
  mounting differs by 180° between sessions.
- Lara decided: `footprint_per_height` **0.86** (env plan §12.2 A, for the next simulator session;
  diagrams updated), and drone flights are chosen by usable windows (`drone_flights.mode: windows`,
  ≥ 3 windows ≥ 80 % labelled, in `data.yaml`; data plan §15, decision 3).
- Side find: Zenodo keeps files in different versions, so S1 must search all of them.

### 22 Dec 2026, late night: bleached coral counts as coral (`1e53356`)
- Lara decided (data plan §15, decision 1): the agent explores bleached and live coral alike, so
  `Bleached_coral` weight 1 in `data.yaml`. `Dead_coral` and every non-coral class (sand, rubble,
  algae, rock) stay at 0.
- C1 rerun with bleached counted as coral: unchanged at threshold 0.3 (recall 133/147, 2 of 18
  no-coral frames wrongly counted).
- Little effect at our sites: the model calls bleaching in 0 % of St-Leu frames and 1.3 % of Trou
  d'Eau frames. Only 19 of 14,821 human-labelled frames show it (La Saline, St-Gilles), so its
  accuracy here is unmeasured.
- Dead coral stays 0 because the model calls it in about 28 % of frames, and 3 of the 18 no-coral
  frames score ≥ 0.3: counting it would mostly pay for rubble.

### 22 Dec 2026, night: all sites, splits per experiment, 20 m window (uncommitted)
- **Reef changed 2023–2025**: boat sessions are used only within 30 days of a drone flight
  (`labels.max_days_from_flight: 30`). Boat days were up to ~1.5 years from a flight.
- **Process everything, choose per experiment** (Lara): the pipeline builds maps for every eligible
  drone flight (`process.sites: all`; boat frames inside the orthophoto, matched by position and
  date, not site name; `projection.crs: auto`). Train/eval sites are picked in the new
  `boatsim/configs/splits.yaml` (named experiments, `active`, eval sets scored separately). The
  simulator part is env plan §12.2 L (to build).
- **Sites**: 7 usable areas: St-Leu, Trou d'Eau, Hermitage, Tessier, La Saline, Étang-Salé (new) in
  Réunion and **Aldabra** (Seychelles, new: 32 orthophotos in `PROCESSED_DATA.zip`, boat and drone
  in the same week, deeper water, C4/C7 not checked there). First experiment: train St-Leu,
  eval Trou d'Eau + Hermitage. 41 of 84 flights hold ≥ 3 windows of 20 m (732 windows).
  Recap: [boatsim/docs/data_sites.md](boatsim/docs/data_sites.md); how-to:
  [boatsim/docs/README_data.md](boatsim/docs/README_data.md).
- **Window 20 m** (Lara): `world.area_m: 20`, `coverage.cell_m: 0.0625` in `env.yaml`; two tests that
  put the boat at (20, 20) now use the window centre (24 pass). Battery warning (300 % of the
  window) until the depth footprint (§12.2 A) is built.
- **`datasets.synthetic` removed** from `data.yaml` (Lara).
- **C1 re-run on 274 human-labelled frames from 6 sites** (`check_c1_labels.py`): at 0.3 recall
  0.92, 4/45 no-coral frames counted. A sweep put 0.25–0.40 within noise; Lara kept 0.3.

- **Simulator: env plan §12 built** (22 Dec 2026, not committed). Footprint = 0.86 × depth each step
  (`camera.footprint_mode: depth`, `footprint_m` 1.0 as reference), maps at their own resolution
  (`maps.resolution_mismatch: keep`), depth layer (`depth.png`), `rgb.jpg`, reward per m² of coral,
  `unmapped_penalty: 0.0` (decided by Lara), `min_mapped_frac` 0.8, `max_turn_rate` 0.8,
  placeholder maps at 1.5 cm/px with ~40 % coral and ~15 % unmapped, and the splits file
  (`boatsim/splits.py`, eval sets logged separately with `--script train_eval`; small patch in
  `embodied/run/train_eval.py` and `dreamerv3/main.py`). 67 tests pass; DreamerV3 debug runs
  (`train` and `train_eval`) work. Baselines, 40 eval episodes on the new placeholders: random
  return 1.4 (value 6 %, always exits), lawnmower 97.2 (value 64 %, battery), so coral reward now
  clearly outweighs the costs (the earlier §9 finding came from the 4 % coral maps).

- **Simulator switched to real maps** (22 Dec 2026, Lara): `maps.source: folder` is the default; the placeholder
  settings moved to `boatsim/tests/procedural.yaml` (tests merge it with `load_config(merge=[...])`).
  Rebuilt Trou d'Eau tiles (49, aligned 2 m north, min_mapped_frac 0.8): all hold a window; coral 65 % of the
  window's mapped area (median; **not reproducible on the current tiles**, recomputed 23 Dec: 53 %, see the 23 Dec
  Maps section), depth 0.96 m, footprint 0.65–0.97 m (median 0.81). Baselines on
  `eval/trou_deau`, 30 episodes: random −1.7, lawnmower 70.9 (value 34 %; 1 m lanes leave gaps). The camera
  upsamples on 90 % of steps (1.5 cm maps; going to 1 cm is Lara's call, raised by the data session). Training waits for the St-Leu tiles.

### 22 Dec 2026, night: data pipeline built (uncommitted)
- `boatsim/data/` (data plan §9): Zenodo client with cached API answers and resumable zip-member
  fetch, S1–S9, `python -m boatsim.data.prepare`. Tiles are written with the simulator's own
  `WorldMap.save` (depth.png, rgb.jpg, env plan §12.2 C, J) and kept only if `maps.try_window` finds a
  window. Tests: `boatsim/tests/test_data_pipeline.py`. `.venv` gained rasterio, pandas 2.3, pyarrow 17.
- **S1 over the whole Atlas:** 41 of 85 drone flights eligible, 792 windows of 20 m, 65 GB of
  orthophotos (`processed/seatizen/eligible.csv`).
- **First flight** `20231204_REU-TROU-DEAU_UAV-01_01`: 11 boat sessions, 87,760 frames, coral 54 %;
  **drone and boat disagree by 2.0 m north** (all 11 sessions agree; C4 at St-Leu had found 0), so S6
  applies the shift; 49 tiles of 50 m, depth median 0.95 m. Previews show coral value on coral heads.

---

## Next steps

1. **Push `boatsim-draft`** to the private repo when ready (data side committed as `5e38b61`, window as `7de9783`).
2. **A new simulator session builds env plan §12** (milestone 9), including §12.2 L (the splits
   file and eval sets scored separately). Window decided: 20 m.
3. **Open data questions** (data plan §15): none left that block building. Later: whether to add
   Tessier, La Saline, Étang-Salé to training (`reunion_more_train` in `splits.yaml`), and C4/C7 at
   Aldabra before using it.
   - (decided: AMP2026 files deleted; value = `label` at threshold 0.3; unlabelled area `unmapped`;
     drone flights by usable windows; footprint 0.86 × depth; coral = live + bleached;
     30-day boat–drone limit; all eligible flights processed; splits per experiment; 20 m window;
     synthetic block removed.)
4. **Revisit the reward weights** after the placeholder maps get real coral density (env plan §12.2 I).
5. **First Dreamer run** on procedural maps (env plan milestone 6): its learning curve should be
   clearly above random, then compare it with the lawnmower.
6. **Finish the Seatizen maps**: St-Leu (running), then the other eligible flights with `--clean-raw` (≈ 8 h of downloads); D6 with the simulator session.
7. Later: ablations (milestone 7) and replacing placeholders with measured values (milestone 8).
8. **Maybe explore later: maps from boat-frame mosaics** instead of drone orthophotos (data plan
   §16.1). The Seatizen team now publishes OpenDroneMap mosaics built from the boat's own frames,
   e.g. https://zenodo.org/records/17309845 (1 mm/px, one ≈ 45 × 90 m survey). They would match the
   real camera's look and need no drone/boat alignment, but cover little area. Parked by Lara
   22 Dec 2026: stay with the drone orthophotos. First step if picked up: count how many boat
   sessions have one.

## 23 Dec 2026: first DreamerV3 run on real Seatizen maps (simulator session)

Everything needed for the report about this run. Run folder (local disk, not in git):
`/var/tmp/landauro/logdir/boat/stleu_s12m_v1`.

### Maps
- Experiment `reunion_baseline` (boatsim/configs/splits.yaml): **train** on St-Leu
  (REU-ST-LEU, 292 tiles of 25 × 25 m from 11 drone flights, 2023–2025), **eval** on
  Trou d'Eau (REU-TROU-DEAU, 49 tiles, 1 flight). Hermitage (second eval set) has no tiles
  yet and is skipped automatically (`splits.ready_eval_sets`). The train/eval overlap check
  passes: no reef is in both.
- All tiles at 1.5 cm/px, EPSG:32740. Checked through the simulator's own loader: 290/292
  St-Leu tiles give a 20 × 20 m survey window (the 2 misses are mostly unmapped 2025-06-17
  tiles; `world.min_mapped_frac` 0.8). Coral share (value > 0.5) of a tile's mapped area:
  median 53 % over the 290 usable tiles (per-flight medians range 18–96 %; median of the 11 flight medians
  64 %). Recomputed 23 Dec on identical definitions for both sites: St-Leu 53 % per tile / 55 % per
  20 m survey window; Trou d'Eau 53 % per tile / 53 % per window (medians; 5 random windows per tile), median depth 0.69–2.21 m (overall 1.06 m), camera footprint
  0.32–3.89 m. 20 tiles have no depth (those boat sessions recorded no echosounder data, per
  the data session); the camera uses the fixed 1 m footprint there.
  Per-tile table: `<run>/eval/stleu_tile_check.csv`.
- 5 St-Leu flights have an unclear drone alignment (`align_peak_unclear`, kept at zero
  shift). All 5 are train-only, so they do not affect the eval scores.

### Training setup
- Command: `python dreamerv3/main.py --configs boat size12m --script train_eval --logdir <run>`
  (resumed twice in the same logdir, see below).
- DreamerV3 `size12m` (RSSM deter 2048, hidden 256, 32 × 16 classes; encoder depth 16,
  units 256; lr 4e-5), batch 16 × 64, train_ratio 256, 8 train envs, 4 eval envs (all on
  Trou d'Eau while Hermitage has no maps), 1 eval episode per env every 300 s, seed 0,
  1e6 env steps.
- Simulator (full copy in `<run>/boatsim/config.yaml`): 20 × 20 m survey area, 64 × 64 camera
  image + 64 × 64 coverage image + GPS, heading, velocity, battery. Camera footprint
  follows depth (0.86 × depth, clipped 0.3–4 m). Reward: coral value newly seen (per m²),
  minus energy (0.01), outside-area (0.1) and exit (5) penalties; unmapped penalty 0.
  Episodes end on empty battery, exiting the area, or 1000 steps.
- Hardware: 1 × RTX 3090 (24 GB), 32 GB RAM + 30 GB swap, 12 CPUs, shared machine.
  Wall-clock: about 10.5 h (23 Dec 00:16 → 10:52), 25–36 env steps/s.

### Replay memory and the two restarts
- A replay step takes about **36 KB** in RAM (two 64 × 64 × 3 images plus the agent's saved
  latent state); my first estimate of 24.6 KB counted only the observations.
- Part 1 (steps 0 → 131k): replay capped at 4e5 steps. Nothing was dropped (131k < 4e5).
- Part 2 (131k → 955k): resumed from the 01:22 checkpoint with the full replay (5e6, Lara).
  At 955k the replay held 35 GB; RAM and swap were almost full and the machine was swapping
  heavily.
- Part 3 (955k → 1e6): resumed from the 10:12 checkpoint with `--replay.size 950000` (Lara),
  so the last 5 % replaced the oldest steps.
- Each restart loaded the weights, step counter and replay from the checkpoint; metrics.jsonl
  is continuous (3406 rows, step 0 → 999,809, no gaps). Configs of the parts:
  `config_lowmem_until_resume.yaml`, `config_fullreplay_until_cap.yaml`, `config.yaml`.
  Console logs: `stdout_part2.log`, `stdout.log`; the part-1 console log was overwritten
  during the first restart (startup lines only), its metrics are complete.
- To train without restarts on this machine, use the `lowmem` preset (replay 4e5, about
  15 GB) or a machine with ≥ 64 GB RAM.

### Learning curve (means per 100k-step bin, from metrics.jsonl)

| Steps | Train score | Train value found | Train ep. length | Eval score (Trou d'Eau) | Eval value found | Eval ep. length |
|---|---|---|---|---|---|---|
| 0–100k | 26.7 | 0.18 | 153 | 16.4 | 0.13 | 119 |
| 100–200k | 71.4 | 0.38 | 287 | 23.0 | 0.16 | 173 |
| 200–300k | 106 | 0.51 | 501 | 92.5 | 0.41 | 384 |
| 300–400k | 98.9 | 0.49 | 399 | 67.5 | 0.38 | 339 |
| 400–500k | 117 | 0.54 | 375 | 79.3 | 0.40 | 310 |
| 500–600k | 112 | 0.52 | 394 | 75.3 | 0.46 | 336 |
| 600–700k | 96.6 | 0.50 | 399 | 78.4 | 0.43 | 350 |
| 700–800k | 102 | 0.51 | 378 | 93.6 | 0.43 | 338 |
| 800–900k | 104 | 0.52 | 401 | 91.6 | 0.53 | 363 |
| 900k–1M | 103 | 0.53 | 397 | 78.5 | 0.49 | 366 |

Eval bins hold only 10–19 episodes each (noisy). Training learns fast up to about 250k
steps, then levels off. The St-Leu baselines (40 episodes, `boatsim.tools.baselines --split
train`): random 4.1 ± 12.8 (value 0.06), lawnmower 98.5 ± 76.1 (value 0.47).
Value found = share of the survey area's total coral value the camera has seen.

### Final evaluation (Trou d'Eau, held-out)
- Checkpoint `ckpt/20261223T104841F369188` (last one saved, about step 993k; the script
  does not save at the very end). 40 episodes per policy. **Paired:** episode i of every
  policy resets with seed 12345 + i, so all three survey the same 40 windows (28 different
  tiles) from the same start poses.
- Command: `PYTHONPATH=. .venv/bin/python -m boatsim.tools.eval_checkpoint <run>
  --split eval/trou_deau --episodes 40`. Results with every episode:
  `<run>/eval/eval_trou_deau_40eps.json`.

| Policy | Return | Value found | Coverage | Episode length | Episode ends |
|---|---|---|---|---|---|
| Random | −0.5 ± 6.9 | 0.033 ± 0.023 | 0.039 | 37 | exited 40/40 |
| Lawnmower | 51.2 ± 39.0 | 0.367 ± 0.112 | 0.371 | 294 | battery 40/40 |
| **DreamerV3** | **75.6 ± 49.6** | **0.473 ± 0.106** | **0.459** | 372 | battery 40/40 |

(mean ± std over episodes)

- Paired differences, DreamerV3 − lawnmower (mean ± standard error, 40 pairs):
  return +24.4 ± 2.7 (better in 39/40), value found +0.106 ± 0.014 (36/40),
  coverage +0.088 ± 0.005 (40/40).
- DreamerV3 finds about 29 % more coral value than the lawnmower on a site it never trained
  on, and makes the battery last longer (372 vs 294 steps). It always ends on battery, never
  by leaving the area.
- Returns vary a lot between windows because they count absolute coral value (coral-poor
  windows give low returns for every policy).
- These Trou d'Eau baseline numbers differ from the earlier 30-episode ones (lawnmower 70.9)
  because the windows differ: the earlier run drew them from one continuing random stream.

### Code changes from this work (simulator session)
- `splits.ready_eval_sets`: eval envs and the baselines skip eval sets that have no maps yet;
  log keys still list every set. Test added. (commit 2ba5020)
- Fixed a logging bug in `embodied/run/train_eval.py`: the per-eval-set loop variable
  shadowed the train metrics `agg`, so train losses were logged under
  epstats_eval_<set> (2ba5020). Fixed before this run's logs started.
- `dreamerv3/configs.yaml`: optional `lowmem` preset (replay.size 4e5) instead of a fixed cap
  in `boat` (Lara, 23 Dec). Not committed yet.
- New `boatsim/tools/eval_checkpoint.py`: the paired checkpoint-vs-baselines evaluation
  above. Not committed yet.

### Open points
- Hermitage eval set: needs the remaining 24 flights built (waiting for Lara's OK to the
  data session).
- Depth for the 20 tiles without echosounder data: only possible from other St-Leu dates
  (data session option `depth.source: raster`, Lara's decision).
- Only one seed so far; a report claim of "better than lawnmower" would be stronger with
  2–3 training seeds.
