# Plan: data processing for BoatSim (Seatizen Atlas)

Companion to [boat_env_plan.md](boat_env_plan.md). That plan covers the simulator. This plan covers
how real data becomes the maps the simulator drives over. Rewritten 22 Dec 2026, when the data
source moved from AMP2026 to Seatizen Atlas. The old AMP2026 plan was deleted the same day.

**Status (22 Dec 2026, night):** pipeline code written (`boatsim/data/`, §9), unit tests in
`boatsim/tests/test_data_pipeline.py`; milestones in §11. The data was inspected directly for checks
C1–C7 (§2b, all done); scripts and evidence in [data_checks/](data_checks/). Every value this plan
mentions is in `configs/data.yaml` (§8).

**What already exists in the repo** (built by the simulator session): the simulator itself, including
`boatsim/world.py` (`WorldMap`: loads and saves the §6 folder format), `boatsim/sources/folder.py`
(reads map folders, selected by `maps.source: folder` in `env.yaml`) and `boatsim/config.py`. The
pipeline writes folders that `world.py` already reads. The AMP2026 drafts
(`boatsim/data/srt.py`, `registration.py`) were deleted on 22 Dec 2026.

**Changed 22 Dec 2026 to follow the simulator's next step** (env plan §12, agreed with Lara): the
simulator camera will follow the water depth under the boat, so maps are built at the drone's
full resolution (1.5 cm/px, set here, no longer derived from the camera), carry a depth layer the
simulator reads, and come in smaller tiles. Unlabelled seafloor stays out of the maps (decision 2).

Architecture diagram:
- Online page: https://claude.ai/artifact/Dw871mSh4Cd6iUbrFF5z6r (private to you until you share it)
- Local copy: [boat_data_pipeline.html](boat_data_pipeline.html) in this folder (open it in a browser)
- Text version: the Mermaid diagram at the end of this file

The simulator's diagram is at https://claude.ai/artifact/3Ax12yP6XjChkGUJxjciD9.

---

## 1. The idea in one paragraph

The simulator needs a large top-down image of a reef with real-world scale (the map) and a hidden
**value layer** saying where the coral is. Seatizen has both halves, from two platforms over the same
lagoons. **Drone orthophotos** give the picture. The **survey boat** (an autonomous surface vehicle,
ASV) gives the labels: thousands of downward GoPro frames per session, each with centimetre GPS and
the authors' model scores for about 30 seafloor classes. The pipeline downloads one drone
orthophoto and the boat sessions under it, projects everything into the same metric frame, and
spreads each frame's coral score over the patch of seafloor it saw. The boat's echosounder adds a
depth layer. The simulator only reads the finished map folders (§6), as before.

## 2. What Seatizen contains (checked 22 Dec 2026)

Seatizen Atlas (Ifremer, Réunion; paper: Contini et al., *Scientific Data* 12:67, 2025,
doi 10.1038/s41597-024-04267-z). Data licence CC BY 4.0. Hosted on Zenodo: one record per
session, in the community https://zenodo.org/communities/seatizen-data.

| Item | Finding (how it was checked) |
|---|---|
| Session index | `session_doi.csv` in the Atlas record https://zenodo.org/records/18211765 (v1.2.6, Jan 2026): 589 sessions with name, DOI, place, date. Names are `YYYYMMDD_COUNTRY-PLACE_PLATFORM-N_NN`. Downloaded and read |
| Sessions by platform | ASV (boat) 294, UAV (drone) 85, kite 69, underwater camera 68, scuba 46, others 27 (counted from the index) |
| Boat frames | 2,042,373 frames from ASV sessions, every one with latitude/longitude (`metadata_images.parquet`, same record). GoPro HERO8 Black, 3840 × 2160, "Linear" field of view, about 3 frames/s (one St-Leu session's `metadata.csv`) |
| Boat GPS | Emlid Reach M2, post-processed (PPK). Fix quality over all ASV frames: Q1 (fixed) 79 %, Q2 (float) 9 %, Q5 (single) 12 %. In one St-Leu session the receiver's own σ per axis has median 1 cm east, 0.6 cm north (`GPSsde`, `GPSsdn`) |
| Boat heading | `GPSTrack` (course over ground), `GPSRoll`, `GPSPitch` for 86 % of frames. The camera is fixed to the hull, the boat moving along the frame's short side; its mounting was rotated 180° between two sessions (C7) |
| Boat labels | Model scores (probabilities) per frame for 31 classes, from the authors' DinoVd'eau model: `METADATA/predictions_scores_gps.csv` in each session, with GPS per frame. Only 289 boat frames in the whole Atlas are labelled by people (123 at St-Leu, 42 at Trou d'Eau) |
| Boat depth | Single-beam echosounder (ETC 400). Each session has a depth raster in `PROCESSED_DATA_BATHY.zip`; one St-Leu session's grid is 0.08 m with depths 0.63–1.71 m. The session record states 0.112 m for another session |
| Boat session files | Per session, processed version: `METADATA.zip` ≈ 1 MB, `PROCESSED_DATA_BATHY.zip` ≈ 30 MB, `PROCESSED_DATA_IA.zip` ≈ 1–3 MB (per-class prediction rasters at ≈ 0.37 m), `GPS.zip` 0.1–0.6 GB, `SENSORS.zip` ≈ 0.1 GB, `PROCESSED_DATA_FRAMES.zip` 1.3–2.4 GB (the images) |
| Drone orthophotos | OpenDroneMap orthophoto per UAV session, georeferenced with ground control points. St-Leu flight `20231208_REU-ST-LEU_UAV-01_03` (Hasselblad L1D-20c, 60 m height, 789 images), opened: a cloud-optimised GeoTIFF, **already in UTM 40 S (EPSG:32740), 1.4 cm/px, 323 × 910 m**, RGB + alpha, overviews at 2× to 64×. The file `odm_orthophoto/odm_orthophoto.tif` (2.1 GB) is inside `PROCESSED_DATA_PHOTOGRAMMETRY.zip` (10.6 GB), compressed, so it cannot be read in place but can be fetched alone. The overviews come first in the file: the first 0.57 GB already held every overview down to 4× (5.6 cm/px). Only one of that flight's Zenodo versions has this zip. **All 49 drone flights at the five sites have one (C5)**: COG, EPSG:32740, 1.0–1.6 cm/px (one flight 2.1 cm/px), 0.07–3.9 GB each |
| Human-labelled set | Zenodo record 12819157 (36 GB): 14,492 labelled images, mostly from divers and snorkellers. Not needed. Its labels are also in the Atlas record's `metadata_multilabel_annotation.csv` (8 MB); check C1 used the 165 boat frames among them without downloading any image |

**Sites with both boat and drone data** (counted from the index):

| Site | Boat sessions | Boat frames | RTK-fixed | Frames with coral predicted | Drone flights | Area with a boat frame within 3 m |
|---|---|---|---|---|---|---|
| St-Leu (REU-ST-LEU) | 76 | 590,571 | 87 % | 55 % | 23 | ≈ 11.9 ha |
| Hermitage (REU-HERMITAGE) | 48 | 429,887 | 78 % | 24 % | 8 | ≈ 10.5 ha |
| Trou d'Eau (REU-TROU-DEAU) | 31 | 293,211 | 84 % | 49 % | 8 | ≈ 5.0 ha |
| Tessier (REU-TESSIER) | 15 | 126,170 | 84 % | 38 % | 4 | ≈ 3.3 ha |
| La Saline (REU-LA-SALINE) | 7 | 59,576 | 75 % | 31 % | 6 | ≈ 1.1 ha |

"Coral predicted" = any coral class with predicted label 1 in `metadata_multilabel_predictions`.
Every site has many 40 m windows where at least half the area lies within 3 m of a boat frame, so the
labels are dense enough for the 40 m survey window.

**Drone flights that cover the boat tracks** (share of the site's usable boat frames inside each
orthophoto's own outline, C5; full table in [data_checks/c5_flights.csv](data_checks/c5_flights.csv)):
- Trou d'Eau: `20231204_REU-TROU-DEAU_UAV-01_01` and `20250516_..._UAV-01_01` each 100 %;
  `20250620_..._UAV-01_02` 92 %, `20250619_..._UAV-01_01` 90 %, `20231202_..._UAV-01_01` 67 %, `20250620_..._UAV-01_01` 54 %.
- St-Leu (23 flights including 3 at St-Leu port): `20231208_REU-ST-LEU_UAV-01_03` 49 %; six more flights 27–38 %.
  The St-Leu boat tracks stretch about 2 km along the coast, so no flight holds more than half of
  them: the southern ≈ 900 m of track lies only in flights holding under 25 % each
  ([data_checks/c5_orthophoto_outlines.png](data_checks/c5_orthophoto_outlines.png)). Some of those
  (e.g. `20231208_..._UAV-01_04` 18 %, `20240403_..._UAV-01_03` 17 %) hold 2.9–3.0 ha of labels and
  11–12 windows of 40 m ≥ 80 % labelled, as many as the flights above 25 %.
- Ten flights (Hermitage 3, La Saline 2, St-Leu 2, St-Leu port 2, Trou d'Eau 1) image other parts
  of the lagoon and contain no usable boat frame.

## 2b. Still to check before trusting the data

The facts in §2 come from Seatizen's index tables and record descriptions. These checks look at the
data itself. All done: C1–C4 on 22 Dec 2026, C5–C7 the same evening (scripts and evidence in
[data_checks/](data_checks/)). Results are recorded in the last column.

| # | Check | Why it matters | Done when |
|---|---|---|---|
| C1 | **How accurate the predicted labels are.** Compare the model's scores with the 165 human-labelled boat frames at the two sites (123 St-Leu, 42 Trou d'Eau), using `metadata_multilabel_annotation.csv` from the Atlas record, matched by file name | Almost all boat labels come from a model (DinoVd'eau), not from people. How many are wrong is unknown, and every wrong label becomes a wrong reward | **Done 22 Dec 2026.** The 165 frames come from only 2 sessions (`20240313_REU-ST-LEU_ASV-1_01`, `20240517_REU-TROU-DEAU_ASV-1_03`). None is in the published train/val/test split, and all were labelled May–July 2024, after the model version (2024-04-03), so the model most likely never saw them. People marked live coral in 147 of 165 (89 %, far above the ~50 % site average, so the frames were probably chosen on reef). **Atlas 0/1 predictions:** precision 1.00 (0 false coral), recall 0.84 (23 coral frames missed). **Scores:** AUC 0.96. Coral frames median score 0.80, no-coral frames median 0.11, max 0.36. Threshold 0.5: recall 0.73, 0/18 false; 0.3: recall 0.90, 2/18 false; 0.2: recall 0.95, 8/18 false. Per site at 0.5: St-Leu recall 0.69, Trou d'Eau 0.88. **Limits:** 2 sessions, only 18 frames without coral (a false-coral rate up to ~17 % cannot be ruled out), and labels say whether coral is anywhere in the frame, not how much. **Consequences:** (1) using raw scores (`value.use: score`) gives sand a value of about 0.1–0.3, so the agent would be paid for sand; `value.use: label` with `label_threshold: 0.3` avoids that and keeps 90 % recall: **adopted 22 Dec 2026**, set in `data.yaml` (§7). (2) The value means "coral visible in this ~1–2 m view", so the reward counts m² of seafloor near coral, not m² of coral itself. **Re-checked 22 Dec 2026 on every human-labelled boat frame the model never trained on: 274 frames from 6 sites** (St-Leu 123, Trou d'Eau 42, Grand Fond 45, Tessier 35, Hermitage 24, Aldabra 5 test-split frames; 15 more Aldabra frames are in the model's train/val split and were set aside). Coral now includes bleached on both sides. At 0.3: recall 0.92 (210/229), 4/45 no-coral frames wrongly counted (9 %); at 0.5: recall 0.77, 1/45; at 0.2: recall 0.96, 10/45; AUC 0.97. The old 165 frames give exactly the old numbers. Sites other than St-Leu/Trou d'Eau: recall 0.95, 2/27 false at 0.3. **0.3 stays** (Lara, 22 Dec 2026: a threshold sweep put 0.25–0.40 within noise, 0.35 marginally best on balanced accuracy). Limits: Hermitage has only 2 coral frames (both missed) and Aldabra only 5 (all coral, all found), so neither site's accuracy is really known. Script `data_checks/check_c1_labels.py`, frames in `data_checks/c1_frames.csv` |
| C2 | **The boat frames look like usable seafloor views**: open a sample of frames from one St-Leu session | The frames are the realism reference (§13) and the basis of every label | **Done 22 Dec 2026, passed.** 8 frames of `20231018_REU-ST-LEU_ASV-1_01`: camera points straight down, seafloor sharp, light ripple patterns. The 3 frames scored coral ≈ 1.0 show coral heads; the 3 scored sand (coral ≈ 0.01) show sand and rubble only. Image: [data_checks/c2_boat_frames_stleu_20231018_asv1_01.jpg](data_checks/c2_boat_frames_stleu_20231018_asv1_01.jpg) |
| C3 | **The orthophoto is usable**: fetch one St-Leu orthophoto and look at it | It is the simulator's picture of the reef | **Done 22 Dec 2026, passed** for flight `20231208_REU-ST-LEU_UAV-01_03` (read at 4× overview, 5.6 cm/px). Clear water; coral heads visible as round blobs on sand, reef patches in the south-west; no seams or glint seen in the track area |
| C4 | **Boat GPS tracks line up with the orthophoto**: draw a boat session's track and coral scores on the orthophoto | If drone and boat positions disagree by metres, the coral lands beside the real reef (§12) | **Done 22 Dec 2026 for one pair, passed.** Session `20231018_REU-ST-LEU_ASV-1_01` (666 RTK-fixed frames) on that flight: all frames inside the orthophoto. Correlating each frame's coral score with how much the orthophoto differs from the surrounding sand (0.7 m blur), over shifts of ±8 m in 0.5 m steps: best at **zero shift** (r = 0.48), falling to r ≈ 0.1 at 1.5 m and ≤ 0.24 beyond 5 m. So drone and boat agree within ≈ 0.5 m, and the coral scores sit on coral visible from the air. Images: [data_checks/c4_track_on_orthophoto_stleu.jpg](data_checks/c4_track_on_orthophoto_stleu.jpg) (red = coral score high, blue = low), [data_checks/c4_zooms_24m.jpg](data_checks/c4_zooms_24m.jpg). Other sessions and flights still to check (S6 does this for every map). **Not zero everywhere:** on Trou d'Eau flight `20231204_REU-TROU-DEAU_UAV-01_01` (22 Dec 2026, S6) the boat positions must move **2.0 m north, 0.25 m west** to match the drone image; all 11 boat sessions (3 days) agree within 0.5 m (r 0.56 vs 0.40 at zero shift). S6 applies it; previews show coral value on the visible coral heads afterwards |
| C5 | **Every chosen drone flight has an orthophoto on Zenodo** | Flights without one give no maps | **Done 22 Dec 2026, passed for all 49 drone flights at the five sites** (St-Leu 20 + St-Leu port 3, Hermitage 8, Trou d'Eau 8, La Saline 6, Tessier 4). For each flight, every Zenodo version was listed, and the zip directory and the start of `odm_orthophoto/odm_orthophoto.tif` were read by range request (≈ 6 MB per flight, not the whole file). Each flight has exactly one version holding `PROCESSED_DATA_PHOTOGRAMMETRY.zip`, and for 2 flights it is not the newest version, so S1 must search all versions. Every orthophoto is a cloud-optimised GeoTIFF (deflate) in **EPSG:32740**, 1.0–1.6 cm/px, except `20231208_REU-ST-LEU_UAV-01_04` at 2.1 cm/px (still under the 2.25 cm flag of `projection.max_native_ratio`); 0.07–3.9 GB each. Each file's alpha band (from its smallest overview) replaced the old "image positions + 35 m" stand-in for the flight's extent: share of boat frames, labelled hectares and windows per flight are in [data_checks/c5_flights.csv](data_checks/c5_flights.csv). 10 flights contain no usable boat frame. All of St-Leu's and Trou d'Eau's labelled area lies under at least one orthophoto (§2c). Image: [data_checks/c5_orthophoto_outlines.png](data_checks/c5_orthophoto_outlines.png). Script: `check_c5_orthophotos.py`, `check_c5_coverage.py` |
| C6 | **Depth sign and reference**: the depth raster holds −0.63 to −1.71 m for one session; the record says values are first referenced to the WGS84 ellipsoid | Depth must be depth below the surface for the footprint estimate (§13) | **Done 22 Dec 2026.** `bathy_preproc.csv` has the raw echosounder `Depth` (m below the transducer, negative down) and `Depth_corr`, which the raster uses. **`Depth_corr` is not a depth: it is the seafloor's elevation above the RAR07 geoid (≈ mean sea level)**, = (antenna ellipsoidal height − geoid) − 0.45 m (antenna to transducer) − 1.04 (sound-speed factor) × \|Depth\| × cos(roll)·cos(pitch); this reproduces all 12,656 samples to 3.7 mm sd. The constants are in each session's `prog_config.json` and are the same in the three sessions read (St-Leu 2023 and 2024, Trou d'Eau 2024). Each frame's **`GPSAltitude` is the raw `Depth`** interpolated at the frame time (mean difference 4.8 mm; the frame clock runs on GPS time, 18 s ahead of UTC). So the raw value is the one to use: it is the transducer's range to the seafloor at that frame, without the 4 % sound-speed factor or tilt correction, and C7 measured the footprint against exactly this value. `depth.source: raster` would give elevations, not depths, and would have to be subtracted from the water level. Script: `check_c6_depth.py` |
| C7 | **GoPro field of view underwater** (the 1.4·d × 0.8·d footprint estimate, §13) | Sets the real camera footprint | **Done 22 Dec 2026, by a different method than planned:** from consecutive boat frames instead of paired views with the drone map (U2), which needs no orthophoto and no drone/boat look match. Between two frames 0.33 s apart, the seafloor moves *N* px while PPK GPS says the boat moved *D* m (≈ 0.35 m), so one pixel is *D*/*N* m. 78 matched pairs (SIFT + RANSAC) from two St-Leu sessions (`20231018_..._ASV-1_01`, `20231110_..._ASV-1_04`), depths 0.4–4.4 m. A flat-port refraction model (Snell, n = 1.34) explains the distortion of the motion field. **Along-track (short) side H = 0.86 × d** (bootstrap 5–95 %: 0.79–0.90; per session 0.83 and 0.91), with d = −`GPSAltitude`; across-track (long) side W ≈ 1.39 × d. A linear fit H = 0.89 d − 0.08 m does not resolve a camera-to-transducer offset better than ±0.25 m, so an offset of 0 stays. The fitted in-air field of view (83° × 53°, range 75–91°) confirms the camera ran in Linear mode, not the wider mode the EXIF focal length (15 mm equivalent) suggests. Single pairs scatter (IQR of H/d 0.71–0.99): relief and caustics; below 3 m H/d drops to ≈ 0.7 (6 pairs). **Also found:** the camera is fixed to the hull and the boat moves along the frame's short side, but it was mounted 180° rotated between the two sessions (Oct vs Nov 2023): U2 must fit the orientation per session. Image: [data_checks/c7_footprint_vs_depth.png](data_checks/c7_footprint_vs_depth.png); numbers: `c7_summary.txt`, `c7_pairs.csv`. Scripts: `check_c7_fetch_pairs.py`, `check_c7_footprint.py` |

## 2c. How much usable data there is (counted 22 Dec 2026)

"Usable" = boat frames with the best GPS fix (Q1) that the model did not flag as useless or blurred;
"labelled" = seafloor within `value.max_gap_m` (1.5 m) of such a frame; "under a drone flight" =
inside at least one orthophoto's own outline (its alpha band, C5; until C5 a stand-in of image
positions + 35 m was used, which overstated Hermitage at 8.0 ha and 50 / 25 windows).
A window counts once per non-overlapping grid square of its size with at least 50 % (or 80 %) of it
labelled and under a drone flight (0.5 m grid; script `data_checks/check_c5_coverage.py`).

| Site | Boat frames | Usable | Live coral in usable frames | Labelled | Under a drone flight | 40 m windows ≥ 50 % | ≥ 80 % | 20 m windows ≥ 50 % | ≥ 80 % | Drone flights (with boat frames) |
|---|---|---|---|---|---|---|---|---|---|---|
| St-Leu | 590,571 | 515,012 (87 %) | 56 % | 10.9 ha | 10.9 ha | 63 | 41 | 271 | 203 | 23 (19) |
| Trou d'Eau | 293,211 | 246,185 (84 %) | 50 % | 4.4 ha | 4.4 ha | 28 | 23 | 112 | 100 | 8 (7) |
| Hermitage | 429,887 | 326,796 (76 %) | 26 % | 8.6 ha | 6.8 ha | 39 | 23 | 171 | 118 | 8 (5) |
| Tessier | 126,170 | 104,298 (83 %) | 35 % | 2.9 ha | 2.9 ha | 17 | 11 | 71 | 62 | 4 (4) |
| La Saline | 59,576 | 44,879 (75 %) | 33 % | 1.0 ha | 1.0 ha | 5 | 3 | 22 | 17 | 6 (4) |
| **All five** | 1,499,415 | 1,237,170 | | 27.8 ha | 26.0 ha | 152 | 101 | 647 | 500 | 49 (39) |

For comparison, the simulator's placeholder maps (`maps.procedural`: 64 maps of 72 m) hold about
33 ha, roughly 200 windows of 40 m. St-Leu alone gives about a third of that. The four non-Trou d'Eau
sites together give about 124 windows of 40 m, about 60 % of it. Random window positions and rotations, and
the several drone flights per site (different dates, light and tide), add variety on top of these
counts, but not new reef.

## 3. Which data to use

**Process everything, choose per experiment** (Lara, 22 Dec 2026). The pipeline builds maps for
every eligible drone flight in the Atlas (`process.sites: all` in `data.yaml`): a flight with an
orthophoto and usable boat frames inside it within `labels.max_days_from_flight`, matched by
position and date, not by site name (S1). Today that is 7 areas: St-Leu, Trou d'Eau, Hermitage,
Tessier, La Saline, Étang-Salé in Réunion, and Aldabra in the Seychelles
([data_sites.md](data_sites.md), [data_checks/pairs.csv](data_checks/pairs.csv)). Which maps train
and which evaluate is chosen per experiment in **`configs/splits.yaml`**: named experiments, an
`active` one, several eval sets each scored separately, and a check that no train map overlaps an eval map
on the ground. The simulator reads it (env plan §12.2 L). Changing an experiment needs no reprocessing.

The first experiment (`reunion_baseline`, active):

| Split | Site | Why |
|---|---|---|
| `train` | St-Leu | Most boat data, most coral, 23 drone flights. Tessier, La Saline and Étang-Salé can be added (all small; `reunion_more_train` in `splits.yaml`) |
| `eval` | Trou d'Eau | A different lagoon, so evaluation measures generalisation to an unseen reef. Two flights cover every boat track. The authors' own map paper (arXiv 2502.17883) used these same two lagoons |
| `eval` | Hermitage | **Added 22 Dec 2026 (Lara).** Second eval site: with `max_days_from_flight: 30` it keeps the most 40 m windows of any site (20, two Dec 2023 flights), but only 26 % live coral, so a harder, sparser test. Report each eval site separately |

Splits are by site, never by flight or session, so no reef appears in both. Several drone flights of
one site (different dates, tides and light) each become their own maps: more variety from the same
reef, with the same labels.

## 4. Access: fetch what is needed, keep only finished maps

- **Zenodo API**, no account needed: `https://zenodo.org/api/records/<id>` lists a record's files
  and versions. Files are served from `.../files/<name>/content`. Range requests work (checked).
  Zenodo needs a `User-Agent` header and once answered 403 "unusual traffic" during testing, so
  the client waits between requests (`zenodo.min_interval_s`), retries with back-off, and caches
  every API answer on disk.
- **Only the needed parts are fetched.** From a boat session: `METADATA.zip` (labels, GPS and the
  echosounder depth per frame), about 1 MB; `PROCESSED_DATA_BATHY.zip` (30 MB) only for the depth
  cross-check (S3). From a drone session: the orthophoto member of
  the photogrammetry zip, read by byte range from the zip and decompressed on the fly. Maps are
  built at full resolution (1.5 cm/px, §8), which sits at the end of the file, so the whole
  2.1 GB member is fetched (checked on one flight). The overviews come first (the 4× overview,
  5.6 cm/px, is complete after ≈ 0.6 GB), so a preview is possible before the fetch finishes.
- **Zenodo is slow:** the orthophoto came at about 1.5 MB/s, so ≈ 25 minutes per flight for the
  whole orthophoto. Boat sessions (1 MB each) take seconds each. `prepare` resumes where it stopped and never fetches a file twice.
  Frame images are fetched only for the realism tools (§13).
- **Raw files go to `paths.raw_dir`** on the local disk (`/tmp`, about 130 GB free), and can be
  deleted once a site is built (`prepare --clean-raw`).
- **The simulator never fetches anything.** Fetching per episode would be slow and would trip
  Zenodo's rate limits with 8 training environments. It reads finished map folders from
  `paths.processed_dir`.

Rough sizes [estimate]:
- Fetched to `/tmp` for St-Leu + Trou d'Eau: about 0.1 GB of boat files (`METADATA.zip`, ≈ 1 MB per
  session, 107 sessions; depth comes from the frames, S3), plus 2.1 GB per drone flight (whole
  orthophoto, §4). Processing one flight at a time needs under 10 GB at once (the full-resolution
  orthophoto is ≈ 23,000 × 65,000 px for St-Leu, so S5 reads it in windows).
- Kept on the home disk (≈ 8 GB free): map tiles at 1.5 cm/px. With `rgb.jpg` (quality 90) about
  0.5–1 GB per flight, with PNG several GB, so `output.rgb_format: jpg` is the default (needs the
  small simulator change in env plan §12.2 J).

## 5. Pipeline stages

Each stage is a plain function with arrays in and arrays out. Only S1–S4 touch the network.

| # | Stage | Input → output | Method | Check it reports |
|---|---|---|---|---|
| S1 | **Index** | `session_doi.csv` + `data.yaml` → eligible drone flights, each with its boat sessions and the Zenodo version holding the needed files | Take every drone session (`UAV`) of `process.sites` (default `all`) minus `process.exclude`. For each session, list all versions through the API and pick, per file, the newest version that has it; for drones, the one holding the orthophoto: `PROCESSED_DATA_PHOTOGRAMMETRY.zip` → `odm_orthophoto/odm_orthophoto.tif` in Réunion (C5: exactly one version per flight, not always the newest), `PROCESSED_DATA.zip` → `PHOTOGRAMMETRY/odm_orthophoto/odm_orthophoto.tif` at Aldabra. **Pair boat sessions by position and date, not by name**: a boat session belongs to a flight if any of its usable frames lie inside the orthophoto's alpha outline and it is within `labels.max_days_from_flight` (at Aldabra, drone `aldabra-gigi` flights hold ARM01, Gigi and Dubois boat frames; method in `data_checks/check_pairs.py`). A boat session may serve several flights. Drone flights are then chosen by `drone_flights.mode: windows`: read each orthophoto's header and smallest overview by range request (≈ 6 MB, as in C5), take its alpha outline, and keep the flight if it holds ≥ `min_windows` windows of `world.area_m` that are ≥ `window_labelled_frac` labelled by S2's frames. Boat sessions need this too: for `20231110_REU-ST-LEU_ASV-1_04` the newest version (Oct 2025) holds only a 20.9 GB photogrammetry zip made from the boat frames, and `METADATA.zip` sits in the July 2024 version. The index gives concept DOIs; `/versions` needs a record id (resolve the concept first) and at most 25 per page | sessions found vs expected; drones without an orthophoto |
| S2 | **Boat labels** | each boat session's `METADATA.zip` → table of frames: time, lat, lon, track, fix quality, σ, class scores | Join `predictions_scores_gps.csv` (scores) with `metadata.csv` (fix, σ). Drop frames with fix not in `labels.allowed_fix`, σ above `labels.max_gps_sigma_m`, or scores for `Useless`/`Blurred` above `labels.max_useless_score` | frames kept per session and why others were dropped |
| S3 | **Boat depth** | S2 frame table → depth per frame | `depth.source: frames` (default): the raw echosounder depth stored with each frame (`GPSAltitude`, metres below the boat, C6), the same depth the camera had when the frame was labelled. `raster`: the session's `*_bathy_raster-linear.tif` from `PROCESSED_DATA_BATHY.zip`, as a cross-check. That raster holds `Depth_corr`, the seafloor's elevation above the RAR07 geoid, not a depth (C6), so it must be turned into depth against the water level of the session (antenna height − geoid − 0.45 m at each fix) before use | depth range per session; frames without depth |
| S4 | **Orthophoto** | drone session → `odm_orthophoto.tif` in `raw_dir` | Find the member in the zip's directory by range request, fetch and inflate only that member, whole (§4) | bytes fetched; image size, CRS, native resolution |
| S5 | **Project** | everything → one local metric frame per map | UTM zone 40 S (EPSG:32740, set in `projection.crs`), north up, at `projection.m_per_px` (1.5 cm/px, §8). Row 0 of every raster is the north edge, as `world.py` expects (map frame: x east, y south, origin at the top-left pixel corner); the UTM coordinates of that corner go into `meta.yaml`. Orthophoto resampled (area average; read in windows) to `rgb` + alpha → `mask`. Frames lat/lon → east/north | native resolution vs `m_per_px` (flag a flight coarser than 1.5×); frames inside the orthophoto |
| S6 | **Align** | `rgb` + boat frame points → shift between drone and boat | The drone is georeferenced with control points and the boat with PPK, so they should agree. Check, as in C4: per pixel, how much `rgb` differs from the surrounding sand (colour distance from a 5 m median, blurred 0.7 m); correlate that with the frames' coral scores over shifts up to `align.search_m`; apply the shift only if the peak is clear (`align.min_peak_ratio` over the next *local* maximum ≥ `peak_exclusion_m` away) and smaller than `align.max_shift_m`, otherwise flag the map. On the one pair tested the best shift was 0 (C4) | shift found, peak ratio |
| S7 | **Value layer** | frame points + scores → `value` and "known" area | Per frame: coral score = `max` of the weighted live-coral class scores; frame value = 1 if that score ≥ 0.3, else 0 (§7). Spread each frame's value with a Gaussian of σ `value.splat_sigma_m` and take the weighted mean per pixel. "Known" = within `value.max_gap_m` of a kept frame. The frame depths (S3) are spread the same way (σ `depth.splat_sigma_m`) into `depth`, defined on the same known area | coral share of known area; known area m²; depth range |
| S8 | **Tile** | per-flight layers → tiles of `tiles.size_m` with overlap `tiles.overlap_m`. The tile must hold a rotated window with its fence: size ≥ (`world.area_m` + 2·`hard_boundary_m` + largest footprint)·√2, i.e. 50 m for a 20 m window, 80 m for 40 m (env plan §12.2 E) | Unknown area becomes unmapped by default (`value.unknown_as`, §7). Keep a tile only if the simulator could use it: it must hold a survey window of `world.area_m` with at least `world.min_mapped_frac` mapped (both from `env.yaml`), found by the same random search `boatsim/maps.py` uses at reset (`tiles.check_tries` tries) | tiles kept / dropped, best window's mapped fraction |
| S9 | **Save and report** | → `processed/seatizen/<site>/<flight>_<tile>/` | Build each tile with `WorldMap.from_arrays` and write it with `WorldMap.save` (the simulator's own code, §6); with `depth` and `rgb.jpg` (env plan §12.2 C, J); add the stage checks to `meta.yaml`, and the boat tracks on the preview | flags any failed check |

Why tiles: a whole St-Leu orthophoto at 1.5 cm/px is over 20,000 px on a side. Each of the 12
environment processes (8 train, 4 eval) keeps `world.map_cache_size` (2) maps in memory, so smaller
maps keep memory bounded: a 50 m tile is 3,333 × 3,333 px, about 80 MB loaded with all layers
(about 2 GB for all processes); an 80 m tile is about 200 MB (about 5 GB). The machine has 30 GB.

The simulator picks a map uniformly from the split's folder names at every reset
(`boatsim/maps.py`), so each tile is chosen equally often, however much of it is labelled, and a
site with more flights (more tiles of the same reef) is chosen more often.

## 6. Output format (the contract between data and simulator)

This is the format `boatsim/world.py` reads and writes; the simulator's `folder` map source
(`boatsim/sources/folder.py`) loads it. Written by `WorldMap.save`:
```
<processed_dir>/<dataset>/<map_name>/
  rgb.jpg      top-down image, north up, m_per_px per pixel (or rgb.png)           (required)
  mask.png     > 127 = mapped seafloor (for Seatizen: drone imaged it AND the boat labelled it, by default)
  value.png    0–255 = worth 0.0–1.0, hidden from the agent; the simulator sets it to 0 where unmapped
  meta.yaml    m_per_px (required); WorldMap.save adds height_px, width_px, mapped_frac,
               value_mean_over_mapped; the pipeline adds source DOIs and dates, CRS and
               top-left UTM corner, alignment shift, every stage check
  preview.jpg  image and value overlay side by side (WorldMap.save); the pipeline draws the boat tracks on it
  depth.png    16-bit, water depth in mm, 0 = unknown; sets the camera footprint (env plan §12.2 C)
```

New: `depth.png` and `rgb.jpg`. Today's `world.py` loads only `rgb.png`, `mask.png`, `value.png`
and `meta.yaml` (checked); reading and writing the two new files is part of env plan §12.2 C and J.

| Dataset | How it produces map folders |
|---|---|
| `seatizen` | Stages S1–S9 above |
| `folder` | You put `rgb.png` + `meta.yaml` (and optionally `mask.png`, `value.png`) in place |

## 7. Value layer: what counts as coral

The value comes from the model scores of the boat frames, not from the drone image.

- **Classes and weights** (`value.classes`): each class score is multiplied by its weight. Default:
  weight 1 for every live-coral class (the Acropora and non-Acropora growth forms, Millepora,
  `Living_coral`) and for `Bleached_coral`, weight 0 for everything else, including `Dead_coral`
  (sand, rubble, algae, rock). **Decided by Lara 22 Dec 2026:** the goal is to explore bleached and
  live coral alike. C1 rerun with bleached included: unchanged (recall 133/147, 2/18 false at 0.3;
  bleached score ≤ 0.07 on frames people did not mark bleached). The model rarely predicts bleaching
  here (0 % of St-Leu frames, 1.3 % at Trou d'Eau), and only 19 of 14,821 human-labelled frames show it
  (La Saline, St-Gilles), so its accuracy at our sites is unmeasured. Bleaching is short-lived, so it
  is the value most exposed to the reef changing between boat and drone dates; `labels.max_days_from_flight: 30`
  (§12) limits that. Dead coral stays 0: predicted in ~28 % of frames and ≥ 0.3 on 3 of
  the 18 frames without coral, so it would mostly pay for rubble.
- **Combining** (`value.combine`): `max` (default) takes the highest weighted score, so a frame
  full of one coral type counts fully. `sum` (clipped at 1) is the alternative.
- **Score or label** (`value.use`): `label` (default) makes a frame worth 1 when its combined
  coral score is at least `value.label_threshold` (0.3), else 0. `score` would use the raw
  probability instead. **Why label at 0.3** (decided 22 Dec 2026 from check C1, §2b): raw scores give
  frames without coral 0.1–0.3 (median 0.11, max 0.36), so with `score` the agent would be paid for
  sand all over the map. On the 165 human-labelled frames, a cutoff of 0.3 finds 90 % of coral
  frames (133/147) and wrongly counts 2 of 18 frames without coral. 0.5 would miss 27 % of coral
  (recall 0.73, 0/18 wrong); 0.2 would wrongly count 8 of 18. The check rests on 2 sessions and
  only 18 frames without coral, so this cutoff should be re-checked when more labels exist.
- **Spreading:** a frame sees roughly 0.4–2 m of seafloor at these depths (env plan §12.1), so each frame's
  value is spread with σ = `value.splat_sigma_m` (0.5 m). Where frames overlap, their values are
  averaged.
- **Unknown area** (`value.unknown_as`): parts of the orthophoto with no boat frame within
  `value.max_gap_m` have no label. `unmapped` (default, **decided by Lara 22 Dec 2026**: seafloor
  that looks like coral but never pays would confuse the agent) cuts them out of `mask`. The simulator then
  treats them exactly like the outside of the map: the camera shows `world.outside_rgb` (dark
  water) there, and each step over them costs `reward.outside_penalty` (`boatsim/maps.py`,
  `boatsim/reward.py`); env plan §12.2 F proposes a separate `reward.unmapped_penalty` of 0 and
  windows at least 80 % labelled. `zero` keeps them in the picture with value 0 and no penalty. That keeps more
  imagery but teaches the agent that unlabelled reef is worthless.
- **Rebuild without re-fetching:** `prepare --only-value` recomputes S7–S9 from the cached S2 tables.
- **Quality check (C1 in §2b, done):** on the 165 human-labelled boat frames at the two sites, the
  model's 0/1 labels had precision 1.00 and recall 0.84; the 0.3 cutoff above gives recall 0.90.
- **Later:** a classifier trained on drone pixels with these boat labels, as in arXiv 2508.18958,
  would give value everywhere on the orthophoto, not only along the tracks.

## 8. Hyperparameter file

**Every number in this plan is a default, not a constant.** All of them live in
`dreamerv3/boatsim/configs/data.yaml`, and the code reads them from there. The simulator's settings
are in `env.yaml` (env plan §1b). Each map's `meta.yaml` records the settings it was built with.

**Map resolution is set here:** `datasets.seatizen.projection.m_per_px: 0.015` [design]. The one
orthophoto opened is 1.4 cm/px (C3), and 64 camera pixels at 1.5 cm/px are 0.96 m, about St-Leu's
median footprint (env plan §12.1). Until 22 Dec 2026 it was derived from the camera
(`camera.footprint_m / camera.size_px`); with a footprint that follows depth, the camera resamples
the map instead (env plan §12.2 B). `prepare` still loads `env.yaml` through the simulator's
`boatsim.config.load_config(env_config, data_config)`, for `world.area_m`,
`world.min_mapped_frac` and `world.hard_boundary_m` (tile size and tile check, S8).

| Plan section | Keys in `data.yaml` |
|---|---|
| §4 access, storage | `paths.*`, `datasets.seatizen.zenodo.*` |
| §3 which flights to process | `datasets.seatizen.process`, `drone_flights` (train/eval choice: `configs/splits.yaml`) |
| §5 S2 label filters | `datasets.seatizen.labels.*` |
| §5 S3 depth | `datasets.seatizen.depth.*` |
| §5 S5 projection | `datasets.seatizen.projection.*` |
| §5 S6 alignment | `datasets.seatizen.align.*` |
| §7 value layer | `datasets.seatizen.value.*` |
| §5 S8 tiles | `datasets.seatizen.tiles.*` |
| §5 S9 checks | `datasets.seatizen.qc.*` |
| §6 preview | `output.*` |
| §13 boat frames | `datasets.seatizen.boat_frames.*` |

Which maps the simulator uses is chosen in `configs/splits.yaml` (per experiment, env plan §12.2 L) with `maps.source: folder` in `env.yaml`, not here.
Map folders are written as `<processed_dir>/seatizen/<drone site code>/<flight>_<tile>/` (S9), so
`splits.yaml` patterns such as `REU-HERMITAGE` or `REU-ST-LEU/20231208_*` select them.

Commands:
```bash
cd ~/dreamerv3
.venv/bin/python -m boatsim.data.prepare                           # every site in data.yaml
.venv/bin/python -m boatsim.data.prepare --sites REU-TROU-DEAU
.venv/bin/python -m boatsim.data.prepare --only-value              # recompute value layers from cached labels
.venv/bin/python -m boatsim.data.prepare --clean-raw               # delete fetched raw files
.venv/bin/python -m boatsim.data.prepare --data-config my_data.yaml
```

Dependencies added to `.venv` on 22 Dec 2026: `rasterio` 1.4.4 (GDAL 3.10 in its wheel), `pandas`
2.3.3 and `pyarrow` 17 (both pinned below their numpy-2-only versions, since jax 0.4.30 keeps
numpy 1.26). `scipy`, `requests` and `Pillow` were already there.

Extra commands: `--flights NAME ...` (only these drone flights), `--index-only` (S1 only, writes
`eligible.csv`). Outputs besides the map folders: `processed/seatizen/eligible.csv` (S1, every drone
flight with the reason it is or is not used) and `processed/seatizen/report.csv` (one row per
built flight: frames, coral share, alignment, tiles kept, flags). Working files (frame tables,
outlines, alignment, per-tile imaged masks for `--only-value`) go to `paths.work_dir`.

## 9. Code layout (built 22 Dec 2026)

```
boatsim/data/
  zenodo.py        Zenodo API client: versions, file lists, cached answers, rate limit, retries,
                   fetching one member of a remote zip by byte range
  seatizen.py      S1 index, flight eligibility and spatial boat-drone pairing (as data_checks/check_pairs.py);
                   runs S1–S9 per flight; writes processed/seatizen/eligible.csv (the data_sites.md table)
  boat_labels.py   S2: METADATA.zip → frame table
  depth.py         S3 (frame depths; raster cross-check) + spreading in S7
  ortho.py         S4 + orthophoto reprojection in S5
  align.py         S6
  value.py         S7: class weights, splatting, known area
  tiles.py         S8
  registry.py      dataset name → builder (seatizen)
  prepare.py       command line entry point; loads data.yaml, and from env.yaml the world keys
                   for the tile size and tile check (S8)
  boat_frames.py   §13: fetch selected frames for realism and paired views (not built yet)
boatsim/tools/paired_views.py   §13 (not built yet)
boatsim/tests/test_data_pipeline.py   unit tests (§10)
```

Already in the repo and reused, not rewritten (simulator session): `boatsim/world.py` (`WorldMap.save`
writes the §6 folder; `depth` and `rgb.jpg` are added there by env plan §12.2 C, J), `boatsim/sources/folder.py`
(the simulator's reader for these folders), `boatsim/config.py` (the simulator's `env.yaml` loader;
reuse it for the camera keys if it fits).

Deleted 22 Dec 2026: `data/srt.py`, `data/registration.py` (AMP2026 only, never committed).

## 10. Validation

| Test | How | Pass when |
|---|---|---|
| Index | Count sessions per site from `session_doi.csv` | 77 St-Leu (76 in earlier counts) and 31 Trou d'Eau boat sessions; every chosen drone flight has an orthophoto |
| Remote zip member | Fetch a small member (e.g. `metadata.csv`) from a remote zip | Identical to the same file from a full download |
| Projection | Known lat/lon → UTM 40 S and back | Within 1 mm |
| Splatting | Synthetic frame points with known values | Raster equals the expected blurred values; known area matches `max_gap_m` |
| Alignment | Shift a real map's value layer by a known amount | S6 recovers it within 0.5 m |
| Labels vs people | Model scores vs the 165 human-labelled boat frames | Done (C1): precision 1.00, recall 0.84 for the 0/1 labels; it set `value.use` and `value.label_threshold`. Repeat when more human labels exist |
| By eye | Every `preview.jpg` | Boat tracks lie on the orthophoto where the reef is, and value sits on coral, not sand |

## 11. Milestones

| # | Deliverable | Done when |
|---|---|---|
| D0 | ~~`synthetic.py`, `world.py`~~ | Not needed any more: `world.py` exists, and the simulator makes its own placeholder maps. `synthetic.py` and `datasets.synthetic` were removed on 22 Dec 2026 (§15.7) |
| D1 | `zenodo.py`, S1, S2 for both sites | Frame tables for all 107 boat sessions; positions plotted per site. **Done 22 Dec 2026** for S1 over the whole Atlas: 41 of 85 drone flights eligible, 792 windows of 20 m, 65 GB of orthophotos (`processed/seatizen/eligible.csv`) |
| D2 | S7 on points only (the label check is done, C1) | Coral value per frame mapped for both sites |
| D3 | S3–S6 for one flight: Trou d'Eau `20231204_REU-TROU-DEAU_UAV-01_01` | Orthophoto in UTM with the boat tracks on it; alignment shift reported. **Done 22 Dec 2026:** orthophoto fetched in 23 min (2.5 MiB/s); shift 2.0 m north, applied (C4 row) |
| D4 | S7–S9 for that flight | Tiles with rgb, mask, value, depth and previews. **Done 22 Dec 2026:** 49 tiles of 50 m (≈ 4.5 MB each), coral 54 % of mapped area, depth median 0.95 m; loaded by the simulator's folder source (simulator session) |
| D5 | All chosen flights at both sites | Table of checks; flights without an orthophoto or with failed alignment listed |
| D6 | Hand over to the simulator | `BoatEnv` with `maps.source: folder` (env plan §12.2 K) loads St-Leu for training and Trou d'Eau + Hermitage for eval |

## 12. Assumptions and risks

| Assumption / risk | Effect if wrong | Mitigation |
|---|---|---|
| The value layer uses model predictions, not human labels | Errors in the model become errors in the reward | Label check C1 (§2b): precision 1.00, recall 0.84 on 165 frames; `value.use: label` at 0.3 adopted; threshold and class weights are configurable |
| Drone and boat positions agree (control points vs PPK) | Coral painted beside the real reef | Checked for one St-Leu pair: within ≈ 0.5 m (C4). S6 checks every map and the boat tracks are drawn on every preview |
| ~~Each drone flight has an orthophoto on Zenodo~~ | | **Checked (C5): all 49 have one**, though for 2 flights not in the newest version; S1 still reports any missing |
| ~~The reef did not change between boat and drone dates (2023–2025)~~ Wrong: the reef changed, and boat sessions lie up to ~1.5 years from a flight (median gap 97–460 days per flight) | Coral painted on reef that has since changed, e.g. after bleaching | **`labels.max_days_from_flight: 30`, decided 22 Dec 2026.** It cuts usable 40 m windows (≥ 80 % labelled, summed over kept flights) from 143 to 18 at St-Leu and from 112 to 18 at Trou d'Eau; 20 m windows keep more (194 and 112). Per flight: [data_checks/c5_flights_30d.csv](data_checks/c5_flights_30d.csv); per site and for 60/90 days: [data_sites.md](data_sites.md) |
| One frame's view is ≈ 0.4–2 m (depends on depth) | Spread too wide or too narrow | `value.splat_sigma_m`; later scaled by each frame's depth |
| Home disk nearly full (≈ 8 GB) | Full-resolution tiles do not fit | `rgb.jpg`; one site at a time; count tile sizes in the S9 report |
| Flights with coarser orthophotos than 1.5 cm/px | Blurry maps | S5 flags them; such flights can be left out |
| Aldabra behaves like Réunion (labels, alignment, depth, footprint) | Wrong value or footprint on Aldabra maps | C4, C6, C7 were run on Réunion only, and C1 has only 5 fair Aldabra frames. Before trusting Aldabra: repeat C4 (alignment) and C7 (footprint) on one Aldabra flight. Aldabra is deeper (ARM01 median 3.8 m, footprint ≈ 3.3 m) and its best orthophoto is 2.3 cm/px (flagged by S5) ([data_sites.md](data_sites.md) §5) |
| The camera is aligned with the hull and `GPSTrack` is its heading | Paired views rotated | C7: the camera is fixed to the hull with the direction of travel along the frame's short side, but mounted 180° rotated between two sessions, and frames rotate ≈ 4° between consecutive frames (yaw wobble). Only matters for §13: fit the orientation per session there |
| Zenodo rate limits | Slow or blocked fetches | Cached index and API answers, `min_interval_s`, retries; boat files are small |
| Area near the tracks only | Fewer usable windows | Labels are dense (§2 table); unknown area handled by `value.unknown_as` |
| Tiles are picked uniformly by the simulator | Sites or flights with many tiles dominate training | Count tiles per site in the S9 report; `drone_flights.mode: list` to balance |

## 13. Boat frames: realism and the real footprint

The Seatizen boat frames are what a survey boat's downward camera actually sees, already placed
with centimetre GPS and a heading. This replaces the AMP2026 boat-footage branch and removes its
hardest part, the clock sync.

| # | Use | What it gives |
|---|---|---|
| U1 | **Realism reference**: a few hundred frames sorted by condition (clear / turbid, sand / reef, depth) | Targets for the simulator's `camera.degrade` settings (blur, haze, colour loss, light patterns) |
| U2 | **Paired views**: for each chosen frame, the simulator's crop of the drone map at the same position and heading | A direct measure of the sim-to-real gap; fitting the crop size to the real frame measures the **footprint** |
| U3 | **World-model test on real sequences**: real frame sequences with actions estimated from GPS speed and turning, fed to the trained world model | Whether its predictions hold on real footage |

**The real footprint is measured (C7, 22 Dec 2026):** the frame covers **0.86·d along track
(short side) × ≈ 1.39·d across track (long side)** of seafloor, with d = −`GPSAltitude`, the raw
echosounder depth stored with each frame (C6). It was measured from the seafloor motion between
consecutive frames and the PPK GPS step, not from paired views. The earlier estimate was 1.4·d × 0.8·d: GoPro
HERO8 "Linear" ≈ 86° × 56° in air, narrowed by water. The long side matched; the short side is about
10 % larger than estimated. The fitted in-air field of view (≈ 83° × 53°) confirms Linear mode.
Footprints per site are in env plan §12.1. The simulator will follow depth each step (env plan
§12.2 A). U2 is still useful as a sim-to-real comparison, but the camera orientation must be fitted per
session: the camera was mounted 180° rotated between Oct and Nov 2023 (C7).

Frames are fetched one by one through the Atlas frame list (file name → frame DOI), so only the chosen
frames are downloaded, not whole 2 GB zips. Settings: `datasets.seatizen.boat_frames.*`.

## 14. What this changes for the simulator

Moved to env plan §12 on 22 Dec 2026, where the next simulator session picks it up: footprint from
depth, depth layer, map resolution, reward per m², window size, unlabelled area, dynamics and GPS
values, `rgb.jpg`, and the `env.yaml` settings for `maps.source: folder` (root
`/var/tmp/landauro/data/boatsim/processed/seatizen`, train `REU-ST-LEU/*`, eval `REU-TROU-DEAU/*`).

## 15. Decisions needed from you

1. ~~What counts as coral~~: **decided 22 Dec 2026**, live-coral classes and `Bleached_coral` at
   weight 1, `Dead_coral` and all non-coral classes at 0, combined with `max` (§7, `data.yaml`).
2. ~~Unlabelled drone area~~: **decided 22 Dec 2026**, cut out (`unmapped`, §7).
3. ~~Drone flights~~: **decided 22 Dec 2026**, each flight becomes its own maps; a flight is used if
   its orthophoto holds at least 3 non-overlapping windows of `world.area_m` that are ≥ 80 %
   labelled (`drone_flights.mode: windows`, `min_windows`, `window_labelled_frac` in `data.yaml`).
   It replaced the share-of-boat-frames rule (≥ 25 %), which kept 7 of St-Leu's 23 flights and
   dropped every flight over its southern ≈ 900 m of reef (C5). Counted with today's outlines:
   19 St-Leu and 7 Trou d'Eau flights with 20 m windows, 17 and 6 with 40 m
   ([data_checks/c5_flights.csv](data_checks/c5_flights.csv)). **With `max_days_from_flight: 30`
   (§12) only 11 and 6 with 20 m windows, 3 and 3 with 40 m** ([data_sites.md](data_sites.md)).
4. ~~Splits~~: **decided 22 Dec 2026**: the pipeline processes every eligible flight, and Lara picks
   train and eval sites per experiment in `configs/splits.yaml` (§3). First experiment: train St-Leu,
   eval Trou d'Eau and Hermitage, scored separately. Options per site: [data_sites.md](data_sites.md).
5. ~~AMP2026~~: **decided 22 Dec 2026**, parked files deleted at Lara's request; Seatizen is the only data source.
6. ~~Scores or labels for value~~: **decided 22 Dec 2026**, `value.use: label` with
   `label_threshold: 0.3` (reasons in §7 and check C1; set in `data.yaml`).
7. ~~`datasets.synthetic` in `data.yaml`~~: **removed 22 Dec 2026** (Lara): the simulator's own
   placeholder maps (`maps.procedural` in `env.yaml`) are the only generator.
8. ~~Survey window~~: **20 m, decided 22 Dec 2026** (Lara; env plan §12.2 E option 1,
   `world.area_m: 20` in `env.yaml`, changeable there). Tiles stay 50 m (`tiles.size_m`, S8).

## 16. Alternatives considered, not implemented

### 16.1 Map images stitched from boat frames instead of the drone orthophoto

*Status: not implemented; could be explored later (noted 22 Dec 2026).*

*Found during C7 (22 Dec 2026), parked by Lara: stay with the drone orthophotos for now.*
The Seatizen team (same authors as the Atlas) has started publishing such mosaics, made with
OpenDroneMap from the boat frames. Example: the newest version (Oct 2025) of boat session
`20231110_REU-ST-LEU_ASV-1_04`, https://zenodo.org/records/17309845, holds a 20.9 GB
`PROCESSED_DATA_PHOTOGRAMMETRY.zip` with a 4.7 GB COG orthophoto in EPSG:32740 at **1 mm/px**,
covering one dense lawnmower survey of ≈ 45 × 90 m (0.39 ha; 7,406 of 8,257 frames reconstructed),
with visible lane stripes and a few holes (`000_photogrammetry_report.pdf` in the record). Not yet
counted: how many boat sessions have one. If explored: count them, then compare one mosaic with the
drone orthophoto under it.

The map `rgb` would come from stitching the boat's own downward frames into a mosaic, placed with
their corrected GPS, heading (`GPSTrack`) and depth. The drone orthophoto would no longer be needed.
Only stages S4–S5 would change: the output still follows the contract in §6, so the simulator
needs no change.

| | Boat-frame mosaic | Drone orthophoto (current plan) |
|---|---|---|
| Look of the camera image | Same camera, depth, water and light as a real boat | Seen from the air through the surface; differs from the boat's view (§13 U2 measures it) |
| Position error between image and labels | None: labels sit on the same frames | ≈ 0.5 m between drone and boat positions (C4, one St-Leu pair) |
| Coverage | Only along the tracks, strips ≈ 0.4–2 m wide (the footprint), with gaps between transects | The whole flight area |
| Stitching difficulty | High [estimate]: refraction, motion blur, changing light and caustics, and scale that changes with depth | None: Seatizen provides finished orthophotos |
| Download | Many frames (≈ 2 GB zips per session, or frame by frame, §13) | One 2.1 GB orthophoto per flight (§4) |

Main open problems: the gaps between strips would be `unmapped`, so few windows would pass
`world.min_mapped_frac` 0.8 (env plan §12.2 F) unless the tracks are dense. Seams between frames
need structure-from-motion or blending, not GPS placement alone. Worth trying first on one
densely surveyed St-Leu session to see what share of a window it covers.

## Appendix: architecture (Mermaid)

```mermaid
flowchart TB
  subgraph ZEN[Zenodo: Seatizen community]
    IDX[Atlas record<br/>session_doi.csv]
    ASV[Boat sessions<br/>METADATA.zip, BATHY.zip]
    UAV[Drone sessions<br/>orthophoto in PHOTOGRAMMETRY.zip]
    FR[Boat frames<br/>fetched one by one]
  end
  subgraph PIPE[boatsim.data.prepare]
    S1[S1 Index<br/>sessions per site, right version]
    S2[S2 Boat labels<br/>frames: GPS, fix, class scores]
    S3[S3 Boat depth<br/>per-frame echosounder]
    S4[S4 Orthophoto<br/>fetch one zip member, full resolution]
    S5[S5 Project<br/>UTM 40 S at 1.5 cm/px]
    S6[S6 Align<br/>drone vs boat shift]
    S7[S7 Value layer<br/>coral label: score ≥ 0.3, spread per frame]
    S8[S8 Tile<br/>tiles holding a valid window]
    S9[S9 Save and report]
  end
  IDX --> S1
  S1 -- "boat sessions" --> S2
  S1 -- "drone flights" --> S4
  ASV --> S2
  UAV -- "range request" --> S4
  S4 -- "orthophoto" --> S5
  S2 -- "frame points" --> S5
  S2 -- "frame depths" --> S3
  S3 -- "depth points" --> S5
  S5 -- "rgb, mask, points" --> S6
  S6 -- "aligned points, depths" --> S7
  S7 -- "value, depth, known area" --> S8
  S5 -- "rgb, mask" --> S8
  S8 --> S9
  S9 --> OUT[(processed/seatizen/site/flight_tile/<br/>rgb.jpg · mask · value · depth · meta · preview)]
  OUT -- "maps.source: folder, loaded per episode" --> ENV[BoatEnv]
  subgraph REAL[Boat frames, §13]
    U1[U1 Realism set]
    U2[U2 Paired views<br/>real frame vs sim crop]
  end
  FR --> U1
  FR --> U2
  OUT -- "drone map" --> U2
  U1 -- "targets for camera.degrade" --> ENV
  U2 -- "measured footprint" --> ENV
```
