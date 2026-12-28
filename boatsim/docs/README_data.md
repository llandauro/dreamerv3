# How to use the BoatSim data

From the Seatizen boat and drone data to simulator maps, and how to choose what trains and what
evaluates. Last updated 22 Dec 2026.

> **Status (22 Dec 2026, night).** The data pipeline (`boatsim.data.prepare`) is built
> ([boat_data_pipeline_plan.md](boat_data_pipeline_plan.md) §9); S1 has run over the whole Atlas
> (41 of 85 drone flights eligible, `processed/seatizen/eligible.csv`) and the first flight is being
> built. The splits file reader is built in the simulator (`boatsim/splits.py`, env plan §12.2 L).

## 1. The idea

```
Seatizen Atlas on Zenodo          data pipeline (data.yaml)              simulator (env.yaml + splits.yaml)
 drone orthophotos  ─┐                                                    
                     ├─►  every eligible flight  ─►  map folders  ─►  pick train / eval maps per experiment
 boat frames + GPS  ─┘    (boat frames inside it,     rgb, mask,        ─►  BoatEnv  ─►  DreamerV3
   coral labels, depth     within 30 days)            value, depth
```

1. **Process once, everything.** The pipeline turns every drone flight that has boat data under it
   into map tiles. It does not decide train or eval.
2. **Choose per experiment.** `configs/splits.yaml` says which sites train and which evaluate. To
   swap them, edit that file (or pick another named experiment). Nothing is reprocessed.

## 2. The files you edit

| File | What you set there | When |
|---|---|---|
| [`configs/splits.yaml`](../configs/splits.yaml) | **Which sites train and which evaluate**, as named experiments; `active` picks one | Every experiment |
| [`configs/data.yaml`](../configs/data.yaml) | How maps are built: which sites to process (`process.sites`, default `all`), the 30-day rule (`labels.max_days_from_flight`), what counts as coral (`value.*`), map resolution, tile size | Rarely; changing it means re-running the pipeline |
| [`configs/env.yaml`](../configs/env.yaml) | The simulator: boat, camera, reward, window size (`world.area_m`), where maps come from (`maps.source`) | When changing the task |
| `dreamerv3/configs.yaml`, block `boat` | DreamerV3 training: steps, envs, model size | When changing training |

Every number has a short comment saying where it comes from (`[data]`, `[estimate]`, `[design]`).

## 3. Choosing sites for an experiment

1. Look at [data_sites.md](data_sites.md): every usable site, how many windows it gives, how much
   coral, how deep, and what is not checked yet.
2. Open `configs/splits.yaml` and either set `active:` to one of the experiments there, or add your own:

   ```yaml
   experiments:
     my_test:
       train: [REU-ST-LEU, REU-TESSIER]
       eval:
         trou_deau: [REU-TROU-DEAU]           # each eval set is scored on its own
         aldabra: [SYC-ALDABRA-*]
   ```

   Entries are drone site codes (the folder names under `processed/seatizen/`), or patterns such as
   `REU-ST-LEU/20231208_*` (only the 8 Dec 2023 flights).
3. Rules that are checked for you: a site can't be in train and eval at once (`check_overlap`,
   by position on the ground), and an unknown experiment name stops the run.
4. Keep all `SYC-ALDABRA-*` sites in the same split, since they overlap on the ground.

## 4. Building the maps

```bash
cd ~/dreamerv3
.venv/bin/python -m boatsim.data.prepare                        # every eligible flight (data.yaml)
.venv/bin/python -m boatsim.data.prepare --sites REU-TROU-DEAU  # just one site, e.g. to test
.venv/bin/python -m boatsim.data.prepare --only-value           # redo coral layers only (after changing value.*)
.venv/bin/python -m boatsim.data.prepare --clean-raw            # delete downloaded raw files afterwards
```

- Downloads go to `/var/tmp/landauro/data/boatsim/raw` and maps to
  `/var/tmp/landauro/data/boatsim/processed/seatizen/<site>/<flight>_<tile>/`. Local disk, not backed
  up: everything there can be rebuilt.
- Zenodo is slow (≈ 1.5 MB/s, ≈ 25 min per drone orthophoto). The run resumes where it stopped.
- Afterwards, check `processed/seatizen/eligible.csv` (same table as data_sites.md, for the maps actually
  built) and each map's `preview.jpg` (image, coral overlay and boat tracks).

## 5. Running the simulator and training (works today)

Today the simulator uses its own placeholder maps (`maps.source: procedural` in `env.yaml`). Once
maps are built, set `maps.source: folder`.

```bash
cd ~/dreamerv3
.venv/bin/python -m boatsim.tools.play --policy lawnmower --out play.mp4    # watch one episode
.venv/bin/python -m boatsim.tools.baselines --split eval                    # random / lawnmower scores
.venv/bin/python -m pytest boatsim/tests                                    # simulator tests
python dreamerv3/main.py --configs boat debug --logdir /var/tmp/landauro/logdir/boat_debug   # smoke run
python dreamerv3/main.py --configs boat size12m                              # real run (logdir from the boat block)
```

To run another experiment without editing `active`: `--splits NAME` on `play.py` and
`baselines.py` (plus `--split eval/<set>` for one eval set), `--env.boat.splits NAME` for DreamerV3.
Per-set eval scores need `--script train_eval`.

## 6. Checking the data yourself

The checks behind every number are scripts in [data_checks/](data_checks/), with their results
next to them. They need a separate Python with `rasterio` (not in `.venv` yet). Their inputs are kept
on local disk under `/var/tmp/landauro/data/boatsim/zenodo_cache/`:
- `atlas/`: the Atlas index files (`session_doi.csv`, `metadata_images.parquet`,
  `metadata_multilabel_predictions.parquet`, from Zenodo record 18211765)
- `outlines/{reunion,etang_sale,aldabra}/`: each orthophoto's header (`c5_results.json`) and alpha
  outline (`head/<flight>_alpha.npy`)

For example, to redo the site table with a 45-day limit (edit `LIMITS` in the script):
```bash
C=/var/tmp/landauro/data/boatsim/zenodo_cache
python check_pairs.py pairs.csv $C/atlas/metadata_images.parquet $C/atlas/metadata_multilabel_predictions.parquet \
    $C/outlines/reunion $C/outlines/etang_sale $C/outlines/aldabra
```

| Script | Answers | Result |
|---|---|---|
| `check_pairs.py` | Which drone flights have boat frames inside them, within 30/60/90 days, and how many windows | `pairs.csv` (used by data_sites.md) |
| `check_c5_orthophotos.py`, `check_c5_coverage.py` | Does each flight have an orthophoto, and its outline | `c5_flights.csv` |
| `check_c6_depth.py` | What the depth values mean | data plan §2b C6 |
| `check_c7_fetch_pairs.py`, `check_c7_footprint.py` | How big the camera footprint is vs depth (0.86 × depth) | `c7_summary.txt`, `c7_pairs.csv` |
| `measure_boat_motion.py`, `measure_coral_share.py` | Boat speed and turning; coral share | env plan §12.1 |

## 7. Adding data that is not in Seatizen

The simulator reads any folder in the map format of data plan §6 (`rgb`, `meta.yaml` with
`m_per_px`, optional `mask`, `value`, `depth`). Put such folders under `maps.folder.root` and list
them in `splits.yaml` like any site.
