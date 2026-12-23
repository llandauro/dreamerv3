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
| Data pipeline | Switched from AMP2026 to Seatizen Atlas; plan rewritten, data checks C1–C7 all done; **no pipeline code yet** |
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
- `boatsim/data/srt.py` and `registration.py` were written for AMP2026 and are not needed for Seatizen.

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

---

## Next steps

1. **Commit the data-side work**: plans, `data.yaml`, `splits.yaml`, `env.yaml` (window), the test
   fix and `docs/data_checks/` are not committed yet.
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
6. **Build the Seatizen pipeline** (data plan milestones D1–D6), then switch `maps.source` to `folder`.
7. Later: ablations (milestone 7) and replacing placeholders with measured values (milestone 8).
8. **Maybe explore later: maps from boat-frame mosaics** instead of drone orthophotos (data plan
   §16.1). The Seatizen team now publishes OpenDroneMap mosaics built from the boat's own frames,
   e.g. https://zenodo.org/records/17309845 (1 mm/px, one ≈ 45 × 90 m survey). They would match the
   real camera's look and need no drone/boat alignment, but cover little area. Parked by Lara
   22 Dec 2026: stay with the drone orthophotos. First step if picked up: count how many boat
   sessions have one.
