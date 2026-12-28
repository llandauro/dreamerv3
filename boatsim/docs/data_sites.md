# BoatSim data sites: everything we could use

Recap of 22 Dec 2026, from the Seatizen Atlas (Ifremer, CC BY 4.0, Zenodo; index record 18211765).
It is meant to help choose train and eval sites per experiment in
[`configs/splits.yaml`](../configs/splits.yaml). How to run things: [README_data.md](README_data.md).
Pipeline details: [boat_data_pipeline_plan.md](boat_data_pipeline_plan.md).

## 1. What a site needs

A place becomes simulator maps only if it has both:
- a **drone flight (UAV)** with an orthophoto: the picture of the reef (`rgb`), and
- **boat sessions (ASV)** whose frames lie **inside that orthophoto** and were taken **within 30 days**
  of the flight (`labels.max_days_from_flight: 30`, since the reef changed 2023–2025). The boat
  frames give the coral labels (`value`) and the water depth (`depth`).

Boat and drone are matched by **position and date, not by site name**. At Aldabra, for example, the
drone sessions are named `aldabra-gigi` or `aldabra-passe-dubois` and contain boat frames from
`ALDABRA-ARM01`, `-GIGI` and `-DUBOIS`.

The data pipeline builds maps for **every** such flight (`process.sites: all` in `data.yaml`).
Which maps are trained on and which are evaluated is chosen separately, per experiment, in
`splits.yaml`. So the choice can change without reprocessing.

**Window** = the survey area of one episode (`world.area_m`, **20 m** since 22 Dec 2026; 40 m was the
other option, env plan §12.2 E). A window counts if ≥ 80 % of it is labelled and inside the
orthophoto. A flight is used only if it holds ≥ 3 windows (`drone_flights.min_windows`).

## 2. Overview: all places with boat data, drone data or both

| Area | Country | Boat sessions | Usable boat frames¹ | Live coral² | Median depth (10–90 %) | Drone flights | Within 30 days? | Usable? |
|---|---|---|---|---|---|---|---|---|
| **St-Leu** (+ St-Leu port) | Réunion | 76 (Oct 2023 – Nov 2025) | 515,012 | 56 % | 1.2 m (0.7–2.9) | 20 + 3 at the port | yes | **yes** (train now) |
| **Trou d'Eau** | Réunion | 31 (Nov 2023 – Jun 2025) | 246,185 | 50 % | 1.0 m (0.5–1.3) | 8 | yes | **yes** (eval now) |
| **Hermitage** | Réunion | 48 (Feb 2023 – Jun 2024) | 326,796 | 26 % | 0.9 m (0.4–5.6) | 8 | Dec 2023 flights only | **yes** (eval now) |
| **Tessier** | Réunion | 15 (Nov 2023 – Jun 2025) | 104,298 | 35 % | 0.6 m (0.4–0.9) | 4 | yes | yes, small |
| **La Saline** | Réunion | 7 (Jul 2024, May 2025) | 44,879 | 33 % | 0.8 m (0.2–1.0) | 6 | some | yes, small |
| **Étang-Salé** | Réunion | 7 (Dec 2023, Jun 2025) | 40,113 | 55 % | 0.7 m (0.3–1.6) | 2 (Jun 2025) | same day | yes, very small |
| **Aldabra** (ARM01, ARM06, Dubois, Gigi) | Seychelles | 23 (19–24 Oct 2022) | 118,071 | 56 % | ARM01 3.8 m (0.6–6.2) | 33 (32 with orthophoto) | same week | **yes, new** |
| Boucan | Réunion | 27 (Sep–Nov 2023) | 113,277 | 76 % | 4.8 m (2.4–7.0) | none | – | no drone |
| Grand Fond | Réunion | 12 (Jan–Feb 2023) | 60,662 | 67 % | 0.6 m | none | – | no drone |
| Cap Homard, St-Gilles canyon, Cap la Houssaye, Souris Blanche | Réunion | 1–4 each | < 14,000 each | 41–82 % | 5–6 m | none | – | no drone |
| Pointe des Châteaux | Réunion | none | – | – | – | 1 | – | no boat |
| Sarodrano, Ifaty, Anakao | Madagascar | 7 | 0 (no corrected GPS) | – | – | none | – | no drone, no RTK |
| St-Brandon, Saya de Malha | Mauritius | 9 | 0 (no corrected GPS) | – | – | none | – | no drone, no RTK |
| Le Morne and ~25 other places | Mauritius, Madagascar | kite sessions only | – | – | – | none | – | not a boat, no drone |

¹ GPS fix 1 (corrected, ~1 cm) and not flagged useless or blurred by the model.
² Share of usable frames in which the model (DinoVd'eau) predicts any live-coral class.

## 3. How much each usable site gives

Per drone site: 40 m windows (flights kept) / **20 m windows (flights kept, the window now used)**, for different
limits on the boat–drone gap. Windows are summed over flights, so the same reef seen on two dates
counts twice. Bold column = today's setting.

| Drone site | Drone flights (with orthophoto) | Flight months | Orthophoto cm/px | **30 days** | 60 days | 90 days | Any date |
|---|---|---|---|---|---|---|---|
| REU-ST-LEU | 20 (20) | 2023-12, 2024-04, 2025-05, 2025-06 | 1.2–2.1 | 18 (3) / 194 (11) | 44 (6) / 294 (11) | 44 (6) / 294 (11) | 126 (16) / 654 (18) |
| REU-ST-LEU-PORT | 3 (3) | 2024-04 | 1.0–1.4 | 0 (0) / 0 (0) | 0 (0) / 0 (0) | 0 (0) / 0 (0) | 11 (1) / 54 (1) |
| REU-TROU-DEAU | 8 (8) | 2023-12, 2025-05, 2025-06 | 1.0–1.4 | 18 (3) / 112 (6) | 34 (5) / 178 (6) | 55 (6) / 262 (6) | 112 (6) / 491 (7) |
| REU-HERMITAGE | 8 (8) | 2023-12, 2024-04 | 1.3–1.4 | 20 (2) / 101 (2) | 20 (2) / 101 (2) | 26 (2) / 130 (2) | 36 (3) / 196 (5) |
| REU-TESSIER | 4 (4) | 2024-04, 2025-06 | 1.4–1.4 | 0 (0) / 31 (3) | 6 (1) / 57 (3) | 6 (1) / 57 (3) | 19 (2) / 113 (4) |
| REU-LA-SALINE | 6 (6) | 2023-12, 2025-05 | 1.3–1.4 | 0 (0) / 19 (2) | 0 (0) / 25 (3) | 0 (0) / 25 (3) | 8 (2) / 84 (6) |
| REU-ETANG-SALE | 2 (2) | 2025-06 | 1.0–1.2 | 0 (0) / 5 (1) | 0 (0) / 5 (1) | 0 (0) / 5 (1) | 0 (0) / 23 (1) |
| SYC-ALDABRA-ARM01 | 13 (13) | 2022-10 | 1.6–7.9 | 29 (3) / 213 (9) | 29 (3) / 213 (9) | 29 (3) / 213 (9) | 29 (3) / 213 (9) |
| SYC-ALDABRA-ARM06 | 7 (6) | 2022-10 | 1.3–3.2 | 0 (0) / 0 (0) | 0 (0) / 0 (0) | 0 (0) / 0 (0) | 0 (0) / 0 (0) |
| SYC-ALDABRA-GIGI | 3 (3) | 2022-10 | 3.3–4.3 | 0 (0) / 29 (3) | 0 (0) / 29 (3) | 0 (0) / 29 (3) | 0 (0) / 29 (3) |
| SYC-ALDABRA-PASSE-ARM01 | 1 (1) | 2022-10 | 5.0–5.0 | 0 (0) / 0 (0) | 0 (0) / 0 (0) | 0 (0) / 0 (0) | 0 (0) / 0 (0) |
| SYC-ALDABRA-PASSE-DUBOIS | 4 (4) | 2022-10 | 1.0–1.6 | 0 (0) / 10 (1) | 0 (0) / 10 (1) | 0 (0) / 10 (1) | 0 (0) / 10 (1) |
| SYC-ALDABRA-PASSE-DUBOIS-40M | 4 (4) | 2022-10 | 1.0–1.5 | 0 (0) / 8 (2) | 0 (0) / 8 (2) | 0 (0) / 8 (2) | 0 (0) / 8 (2) |
| SYC-ALDABRA-PASSE-DUBOIS-MSP | 1 (1) | 2022-10 | 1.6–1.6 | 0 (0) / 10 (1) | 0 (0) / 10 (1) | 0 (0) / 10 (1) | 0 (0) / 10 (1) |

Aldabra's drone site codes overlap on the ground (for example `aldabra-gigi` flights also cover ARM01
reef). Keep all `SYC-ALDABRA-*` in the same split.

## 4. Every flight with labels within 30 days

Only flights with at least one 20 m window are listed. The rest image reef without boat frames
from the same month. All flights: [data_checks/pairs.csv](data_checks/pairs.csv), which also
has the 60-day, 90-day and any-date numbers, ortho area and nearest boat date.

| Flight | Boat sessions ≤ 30 d | Live coral | Labelled ha | 40 m windows | 20 m windows | cm/px |
|---|---|---|---|---|---|---|
| `20231208_REU-ST-LEU_UAV-01_01` | 8 | 87% | 2.25 | 9 | 44 | 1.4 |
| `20231208_REU-ST-LEU_UAV-01_02` | 2 | 41% | 0.50 | 0 | 6 | 1.4 |
| `20231208_REU-ST-LEU_UAV-01_03` | 4 | 61% | 0.81 | 2 | 15 | 1.4 |
| `20231208_REU-ST-LEU_UAV-01_04` | 3 | 55% | 0.75 | 1 | 11 | 2.1 |
| `20231208_REU-ST-LEU_UAV-01_06` | 3 | 62% | 0.83 | 1 | 11 | 1.4 |
| `20240403_REU-ST-LEU_UAV-01_01` | 7 | 68% | 1.28 | 2 | 24 | 1.4 |
| `20240403_REU-ST-LEU_UAV-01_02` | 2 | 70% | 0.25 | 0 | 3 | 1.4 |
| `20240406_REU-ST-LEU_UAV-01_01` | 3 | 28% | 0.80 | 1 | 13 | 1.4 |
| `20250514_REU-ST-LEU_UAV-01_02` | 9 | 39% | 1.55 | 4 | 27 | 1.4 |
| `20250519_REU-ST-LEU_UAV-01_01` | 13 | 38% | 1.62 | 5 | 29 | 1.3 |
| `20250617_REU-ST-LEU_UAV-01_01` | 7 | 35% | 0.87 | 0 | 11 | 1.4 |
| `20250617_REU-ST-LEU_UAV-01_02` | 3 | 36% | 0.11 | 0 | 1 | 1.4 |
| `20231202_REU-TROU-DEAU_UAV-01_01` | 11 | 46% | 1.70 | 6 | 33 | 1.0 |
| `20231204_REU-TROU-DEAU_UAV-01_01` | 11 | 50% | 2.25 | 9 | 45 | 1.4 |
| `20250516_REU-TROU-DEAU_UAV-01_01` | 5 | 57% | 0.89 | 3 | 16 | 1.4 |
| `20250619_REU-TROU-DEAU_UAV-01_01` | 2 | 27% | 0.39 | 1 | 6 | 1.0 |
| `20250620_REU-TROU-DEAU_UAV-01_01` | 2 | 27% | 0.39 | 1 | 6 | 1.0 |
| `20250620_REU-TROU-DEAU_UAV-01_02` | 2 | 27% | 0.39 | 1 | 6 | 1.0 |
| `20231207_REU-HERMITAGE_UAV-01_01` | 11 | 22% | 2.89 | 12 | 54 | 1.4 |
| `20231207_REU-HERMITAGE_UAV-01_02` | 17 | 38% | 2.61 | 8 | 47 | 1.4 |
| `20240404_REU-TESSIER_UAV-01_01` | 5 | 37% | 1.07 | 2 | 16 | 1.4 |
| `20240404_REU-TESSIER_UAV-01_02` | 4 | 39% | 0.46 | 0 | 5 | 1.4 |
| `20250620_REU-TESSIER_UAV-01_01` | 4 | 11% | 0.66 | 0 | 10 | 1.4 |
| `20231205_REU-LA-SALINE_UAV-01_02` | 3 | 15% | 0.72 | 1 | 12 | 1.4 |
| `20250516_REU-LA-SALINE_UAV-01_01` | 2 | 68% | 0.26 | 0 | 2 | 1.4 |
| `20250517_REU-LA-SALINE_UAV-01_01` | 3 | 23% | 0.38 | 0 | 7 | 1.4 |
| `20250618_REU-ETANG-SALE_UAV-01_01` | 2 | 43% | 0.34 | 0 | 5 | 1.2 |
| `20221019_SYC-aldabra-arm01_UAV-02_1` | 2 | 2% | 0.63 | 0 | 8 | 1.7 |
| `20221020_SYC-aldabra-arm01_UAV-02_1` | 2 | 2% | 0.65 | 0 | 8 | 1.6 |
| `20221020_SYC-aldabra-arm01_UAV-02_2` | 8 | 80% | 1.99 | 5 | 29 | 1.6 |
| `20221020_SYC-aldabra-arm01_UAV-02_5` | 1 | 3% | 0.40 | 0 | 6 | 1.7 |
| `20221021_SYC-aldabra-arm01_UAV-02_10` | 5 | 9% | 0.94 | 0 | 11 | 1.6 |
| `20221021_SYC-aldabra-arm01_UAV-02_8` | 5 | 9% | 0.88 | 0 | 13 | 3.4 |
| `20221021_SYC-aldabra-arm01_UAV-02_9` | 4 | 1% | 0.70 | 0 | 9 | 3.4 |
| `20221022_SYC-aldabra-passe-dubois_UAV-02_13` | 5 | 59% | 1.33 | 2 | 10 | 1.5 |
| `20221024_SYC-aldabra-gigi_UAV-02_29` | 4 | 15% | 0.45 | 0 | 5 | 3.4 |
| `20221024_SYC-aldabra-gigi_UAV-02_30` | 7 | 43% | 1.86 | 2 | 19 | 3.3 |
| `20221024_SYC-aldabra-gigi_UAV-02_31` | 3 | 16% | 0.41 | 0 | 5 | 4.3 |
| `20221024_SYC-aldabra-passe-dubois-40m_UAV-02_24` | 5 | 59% | 0.61 | 0 | 3 | 1.0 |
| `20221024_SYC-aldabra-passe-dubois-40m_UAV-02_26` | 2 | 17% | 0.38 | 0 | 5 | 1.5 |
| `20221024_SYC-aldabra-passe-dubois-MSP_UAV-02_27` | 5 | 59% | 1.39 | 2 | 10 | 1.6 |
| `20221025_SYC-aldabra-arm01_UAV-02_32` | 13 | 60% | 5.09 | 19 | 93 | 2.3 |
| `20221025_SYC-aldabra-arm01_UAV-02_33` | 8 | 42% | 2.20 | 5 | 36 | 2.3 |

## 5. Things to know per site

- **St-Leu:** the most data and the most coral. Its boat tracks run ~2 km along the coast, so each
  flight covers only part of them, and most boat days are months from a flight. With 40 m windows,
  3 flights survive the 30-day rule; with 20 m, 11 do.
- **Trou d'Eau:** two flights cover every boat track. The four June 2025 flights have only 2 boat
  sessions nearby and 1 window each. The Seatizen authors' map paper uses St-Leu + Trou d'Eau.
- **Hermitage:** the most 40 m windows after Aldabra, from two Dec 2023 flights, but little coral
  (22 % and 38 % in those flights), so the reward is sparse. It also has the deepest water in Réunion (up to 5.6 m).
- **Tessier, La Saline, Étang-Salé:** small. Useful only as extra training variety, mainly with
  20 m windows.
- **Aldabra (new):** an atoll in the Seychelles, a different ocean region from Réunion. Boat and
  drone are from the same week (Oct 2022), so the reef cannot have changed in between. It has the
  biggest single flight of all (`20221025_SYC-aldabra-arm01_UAV-02_32`: 19 windows of 40 m, 5 ha
  labelled). Caveats:
  - Deeper water (ARM01 median 3.8 m), so the camera footprint is ~3.3 m, not ~1 m. The
    simulator's footprint range must allow that (planned key `camera.footprint_range_m`, env plan §12.2 A).
  - Orthophotos 1.0–7.9 cm/px. The best flight is 2.3 cm/px, just over the 2.25 cm flag
    (`projection.max_native_ratio`). It is built but flagged.
  - Other packaging on Zenodo: the orthophoto is in `PROCESSED_DATA.zip` under
    `PHOTOGRAMMETRY/odm_orthophoto/`, not in `PROCESSED_DATA_PHOTOGRAMMETRY.zip`. Other UTM
    zone (EPSG:32738), handled by `projection.crs: auto`.
  - **Not checked yet:** label accuracy (C1 has only 5 fair Aldabra frames, all coral, all found), drone–boat alignment (C4),
    depth meaning (C6) and footprint (C7) were all checked in Réunion. Aldabra needs at least C4
    and C7 before its numbers are trusted.
- **Not usable:** Boucan has lots of coral (76 %) and deep water, but no drone flight. Madagascar
  and Mauritius boats have no corrected GPS (no fix-1 frames), so their positions are off by metres.

## 6. Suggested setups (you choose in `configs/splits.yaml`)

| Experiment | Train | Eval sets (scored separately) | What it tests |
|---|---|---|---|
| `reunion_baseline` (active) | St-Leu (+ port) | Trou d'Eau; Hermitage | New reef, same island |
| `reunion_more_train` | St-Leu, Tessier, La Saline, Étang-Salé | Trou d'Eau; Hermitage | Does more site variety help? |
| `cross_ocean` | all of the above | Trou d'Eau; Hermitage; Aldabra | A different ocean region, deeper water |

My recommendation: start with `reunion_baseline`, and keep Aldabra out of training so it stays an
unseen test until C4 and C7 are checked there. With the 20 m window St-Leu gives 194 training
windows (11 flights), Trou d'Eau 112 and Hermitage 101 for eval; `reunion_more_train` adds 55 more
(Tessier, La Saline, Étang-Salé).

## 7. Where the numbers come from

- [data_checks/pairs.csv](data_checks/pairs.csv): every drone flight, with boat frames inside its
  orthophoto at 30 / 60 / 90 days / any date. Made by `data_checks/check_pairs.py`.
- Orthophoto headers and outlines: `check_c5_orthophotos.py` (Réunion), the same method for
  Aldabra with `PROCESSED_DATA.zip`.
- Boat stats in §2: `metadata_images.parquet` and `metadata_multilabel_predictions.parquet` from
  the Atlas record. Session dates: `session_doi.csv`.
- Older per-site tables (Réunion only, before the 30-day rule): [data_checks/c5_flights.csv](data_checks/c5_flights.csv),
  [data_checks/c5_flights_30d.csv](data_checks/c5_flights_30d.csv).
