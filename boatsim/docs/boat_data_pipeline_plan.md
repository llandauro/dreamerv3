# Plan: data processing for BoatSim (AMP2026 first)

Companion to [boat_env_plan.md](boat_env_plan.md). That plan covers the simulator. This plan covers
how real data becomes the maps the simulator drives over. Written 22 Dec 2026.

**Status:** plan only, for review. Four untested draft code files exist in `dreamerv3/boatsim/`
(`config.py`, `world.py`, `data/srt.py`, `data/registration.py`); rewrite them freely to match
this plan. The hyperparameter files `configs/data.yaml` and `configs/env.yaml` hold every value
this plan mentions (§7) and are meant to be kept and edited.

Architecture diagram (drone pipeline and boat-footage branch):
- Online page: https://claude.ai/artifact/Dw871mSh4Cd6iUbrFF5z6r (private to you until you share it)
- Local copy: [boat_data_pipeline.html](boat_data_pipeline.html) in this folder (open it in a browser)
- Text version: the Mermaid diagram at the end of this file

The simulator's diagram is at https://claude.ai/artifact/3Ax12yP6XjChkGUJxjciD9.

---

## 1. The idea in one paragraph

The simulator needs **one large top-down image of a reef with real-world scale** (a map), plus a
hidden **value layer** saying how much each spot is worth. AMP2026 does not ship such a map. It
ships drone **videos** and, for each video, a subtitle file with **GPS and altitude per frame**.
So the pipeline places each video frame at the right spot and angle on a shared canvas and blends
them into one map, then scores the map to make the value layer. The simulator only ever reads the
finished map folders. It never touches raw data, so any other dataset works too, as long as it
produces the same folder format.

## 2. What the AMP2026 mapping data actually contains (checked 22 Dec 2026)

| Item | Finding | Used? |
|---|---|---|
| `Mapping/Single-Drone/Video Data/*.MP4` | 19 videos, 0.27–1.6 GB, **3840×2160 HEVC, 29.97 fps**, camera points straight down | Yes: source of the map |
| `*.SRT` next to each video | Per frame: time, **latitude, longitude, relative altitude**, focal length (24 mm equiv.), exposure. **No heading, no gimbal angle** | Yes: GPS and altitude |
| `*.LRF` | Low-resolution preview copies of the videos | No |
| `Telemetry Data/FlightRecord_*.txt` | DJI flight logs in an **encrypted binary** format | No (would need DJI's decoder and a key) |
| `Drone-Surface Vehicle/Drone/...` | Drone videos with the boat in view, 61–68 m altitude | Not by default (moving boat in the map) |
| `Drone-Surface Vehicle/Surface Vehicle/...` | Boat's own downward camera videos (7–13 GB), GNSS and IMU in `.xlsx` | Not for maps; for realism and validation (§13) |
| `Tracking/...` | Drones and divers' cameras following swimmers and submerged robots | No (not seafloor survey data) |
| Labels | None for coral or habitat | → value layer must be made (§6) |
| Licence | CC BY 4.0; cite the arXiv paper 2603.04225 | |

Single-Drone video `DJI_20260127162314_0200_D` has no `.SRT`, so it cannot be placed and is skipped.
(The copy of `0192` under `Drone-Surface Vehicle` also lacks one, but the Single-Drone copy has it.)

**Flights with GPS** (from the `.SRT` files), grouped by where they are:

| Area (GPS centre) | Flights | Altitude | Ground covered per flight |
|---|---|---|---|
| area_1 (13.1956 N, −59.6422) | 0184, 0186, 0199 | 30–38 m | 77–105 × 84–199 m |
| area_2 (13.1925 N, −59.6414) | 0130, 0131, 0133, 0135, 0136, 0183, 0197 | 48–100 m | 41–145 × 99–185 m |
| area_3 (13.1912 N, −59.6414) | 0191, 0192, 0194, 0195, 0196 | 25–58 m | 62–333 × 18–170 m |

(Flights 0134, 0137, 0139 are near-straight single passes, 7–36 m wide; they can be added later.)

**Ground resolution.** One video frame at altitude *h* covers about 1.5·*h* × 0.84·*h* metres. That is
1 cm/px at 25 m and 4 cm/px at 100 m, both finer than the simulator camera's 6.25 cm/px. So every
flight has enough detail.

**First look** (flight 0194, 25 m): clear reef structure, sand channels, and **white foam from
breaking waves** in the shallows. Foam and sun glint must be kept out of the value layer.

## 3. Access: stream, don't download

Hugging Face file URLs support byte-range requests. The video decoder (PyAV, already in the venv)
reads straight from the URL. Tested on flight 0194: about 20 frames/s, the same speed as from a
local file. `.SRT` files are under 1.2 MB and are read into memory.

- Default `access: stream`: no video is stored. Only finished maps are written.
- Option `access: download`: saves videos to `paths.raw_dir` first (local disk, `/tmp`, 133 GB free),
  for rebuilding maps many times.
- Storage for finished maps: roughly 10–80 MB per flight, under 1 GB for all 15. The home disk has
  8.4 GB free, so no clean-up is needed now.
- Time: decoding dominates, at about the flight's length × 1.5. All 15 flights take roughly
  30–40 minutes.

## 4. Pipeline stages

Each stage is a plain function with arrays in and arrays out. Only stage 2 touches the network.

| # | Stage | Input → output | Method | Check it reports |
|---|---|---|---|---|
| 1 | **Index & select** | `.SRT` → list of frames to use, each with GPS and altitude | Keep one frame every `frame_interval_s` (0.5 s). Drop frames whose altitude is more than `altitude_tolerance_m` from the flight's median (take-off, landing, climbs) | frames kept, altitude used |
| 2 | **Decode** | video URL → for each kept frame: small grey image (768 px wide) + colour image at map scale | One pass through the video, keeping only the selected frames. The colour size comes from the altitude and the camera's field of view (prior scale), ×1.25 margin | frames decoded |
| 3 | **Register** | consecutive grey frames → how far the camera moved, in pixels, + a quality score | Phase correlation (FFT), after removing broad brightness changes and tapering the edges. Steps with a low peak or a jump larger than 35 % of the frame are marked untrusted | % steps trusted |
| 4 | **Fit heading and scale** | pixel steps + GPS steps → metres per pixel, camera heading over time | For each trusted step, GPS step ÷ image step is one complex number: its size is metres/pixel and its angle is the camera heading. Scale: median over the flight (altitude is constant). Heading: Gaussian-smoothed over time (`heading_smoothing_sigma_s`, 3 s), so slow turns are followed | scale vs. prior from altitude (should agree within ~20 %), heading spread |
| 5 | **Fuse track** | steps in metres + GPS → final position of every frame | Least squares: follow image steps closely (σ 5 cm), GPS loosely (σ 2 m). Locally sharp from images, no long-range drift thanks to GPS | RMS distance track ↔ GPS (flag if > 3 m) |
| 6 | **Mosaic** | colour frames + positions + headings → map image + "was imaged" mask | Each map pixel looks up where it falls in each frame (inverse mapping, bilinear). Frames are blended with weights that are highest at the frame centre, ignoring a 4 % border | map size, mapped area m² |
| 7 | **Value layer** | map image → value 0–1 per pixel | Method chosen in config (§6). Foam and glare are set to 0 everywhere | mean value over mapped area |
| 8 | **Save & report** | → `processed/amp2026/<flight>/` | Files in §5, plus a preview image and the stage checks above in `meta.yaml` | flags any failed check |

Why not use photogrammetry software (OpenDroneMap, COLMAP)? It needs heavy installation, struggles
with moving water surfaces, and corrects for 3-D shape we do not need. At 25–100 m altitude the
reef is close to flat. The simple approach above keeps every step visible and testable. If its
maps turn out poor, photogrammetry is the fallback, or asking the AMP2026 authors for their
OpenDroneMap mosaics.

## 5. Output format (the contract between data and simulator)

```
<processed_dir>/<dataset>/<map_name>/
  rgb.png      top-down image, north up, m_per_px per pixel
  mask.png     255 = real seafloor was imaged here, 0 = nothing
  value.png    0–255 = worth 0.0–1.0   (hidden from the agent)
  meta.yaml    m_per_px, source, flight, GPS origin, every stage check
  preview.jpg  image and value overlay side by side, for checking by eye
```

The simulator loads only these folders. A new dataset needs only to produce them:

| Dataset | How it produces map folders |
|---|---|
| `amp2026` | Stages 1–8 above |
| `synthetic` | Generator draws rgb, mask and an exact value layer from known coral classes; no stages 1–6 |
| `folder` | You put `rgb.png` + `meta.yaml` (and optionally `mask.png`, `value.png`) in place, e.g. a Seatizen orthophoto or a NOAA mosaic; stage 7 fills in a missing value layer |

## 6. Value layer options

AMP2026 has no coral labels, so any value layer is a choice. Set by `datasets.<name>.value.method`:

| Method | What counts as valuable | Good for | Weakness |
|---|---|---|---|
| `uniform` | Every mapped, non-foam pixel = 1 | Pure coverage task; first real-data test | Ignores habitat |
| `reef_color` (proposed default) | Pixels darker or browner than the turquoise sand channels, after smoothing; thresholds in config | "Go to reef, not sand" | Crude proxy: cannot tell live from dead coral |
| `file` | A hand-made `value.png` you paint in an image editor | Best accuracy on a few maps | Manual work |
| later: `segmenter` | A coral segmenter (e.g. trained on Coralscapes) | Habitat classes | Trained on underwater photos; may not transfer to drone views (risk 1 in the handoff) |

The value layer can be rebuilt without re-decoding: `prepare --only-value` reads the saved `rgb.png`.

## 7. Hyperparameter file

**Every number in this plan is a default, not a constant.** All of them live in
`dreamerv3/boatsim/configs/data.yaml`, and the code reads them from there. The simulator's own
settings are in a separate file, `env.yaml` (see [boat_env_plan.md](boat_env_plan.md) §1b), so
data experiments and simulator experiments don't mix.

To experiment: copy `data.yaml`, edit the copy, and run
`prepare --data-config my_data.yaml`. Each map's `meta.yaml` records the settings it was built
with, so maps made with different settings can be told apart.

Where each value in this plan lives:

| Plan section | Keys in `data.yaml` |
|---|---|
| §3 access, storage | `paths.processed_dir`, `paths.raw_dir`, `datasets.amp2026.access` |
| §2 flights, train/eval split | `datasets.amp2026.flights`, `datasets.amp2026.splits` |
| §4 stage 1 (select) | `processing.frame_interval_s`, `altitude_tolerance_m`, `min_altitude_m` |
| §4 stage 2 (decode) | `processing.camera_hfov_deg`, `store_scale_margin`, `register_width_px` |
| §4 stage 3 (register) | `processing.highpass_px`, `min_match_peak`, `max_step_frac` |
| §4 stage 4 (fit) | `processing.min_gps_step_m`, `heading_smoothing_sigma_s` |
| §4 stage 5 (fuse) | `processing.fusion.image_step_sigma_m`, `fusion.gps_sigma_m` |
| §4 stage 6 (mosaic) | `processing.mosaic_m_per_px`, `frame_border_frac`, `blend`, `max_canvas_px` |
| §4 stage 8 checks, §9 | `datasets.amp2026.qc.*` (trusted steps, scale error, heading spread, track RMS, mapped area) |
| §5 preview image | `output.preview_px`, `preview_jpeg_quality`, `preview_value_opacity`, `preview_unmapped_grey` |
| §6 value layer | `datasets.amp2026.value.method` and its `reef_color`, `file`, `foam` blocks |
| §13 boat footage | `datasets.amp2026_boat.*` (`frames`, `flags`, `sync`, `pairs`, `qc`) |
| Synthetic maps | `datasets.synthetic.*` (sizes, colours, classes, seeds, train/eval seed separation) |

`processing.*` is short for `datasets.amp2026.processing.*`.

Which dataset the simulator trains on is chosen in `env.yaml` (`dataset:`), not here.

Commands (to build):
```bash
cd ~/landauro/dreamerv3
.venv/bin/python -m boatsim.data.prepare                                    # all flights in data.yaml
.venv/bin/python -m boatsim.data.prepare --maps DJI_20260127151747_0194_D
.venv/bin/python -m boatsim.data.prepare --only-value                       # recompute value layers
.venv/bin/python -m boatsim.data.prepare --data-config my_data.yaml         # your own settings
```

## 8. Code layout (to build)

```
boatsim/data/
  srt.py           stage 1: parse .SRT, GPS → local metres          (draft exists)
  video.py         stage 2: open URL or file, decode selected frames
  registration.py  stages 3–5: phase correlation, heading/scale fit, fusion   (draft exists)
  mosaic.py        stage 6
  value.py         stage 7: uniform / reef_color / file, foam mask
  amp2026.py       runs stages 1–8 for one flight; lists maps per split
  synthetic.py     generator → map folders
  folder.py        lists user-provided map folders, fills missing value
  registry.py      dataset name → source class
  prepare.py       command line entry point
  boat_footage.py  §13 stages B1–B5: boat telemetry, frames, clock offset, realism set
boatsim/tools/paired_views.py   §13 stage B6
boatsim/world.py   WorldMap: load / save the folder format                    (draft exists)
boatsim/config.py  loads data.yaml + env.yaml                                 (draft exists)
boatsim/configs/data.yaml       every value in this plan (§7)
boatsim/tests/     unit tests and the round-trip test (§9)
```

## 9. Validation

| Test | How | Pass when |
|---|---|---|
| Phase correlation | Shift a real frame by a known amount | Recovered shift within 0.2 px |
| Heading/scale fit | Fake steps rotated and scaled by a known factor, plus GPS-like noise | Recovered within 1° and 1 % |
| **Round trip** | Render a fake drone video from a synthetic map along a known path and heading, then run stages 1–8 on it | Rebuilt map matches the original (pixel error small, no visible seams) |
| First real flight | 0194 (smallest, 25 m) | Checks pass; preview shows no doubled or torn reef |
| Repeat coverage | Two flights over the same area | Same reef features appear within ~2 m of each other |
| By eye | Every `preview.jpg` | Value overlay sits on reef, not on sand or foam |

## 10. Milestones

| # | Deliverable | Done when |
|---|---|---|
| D0 | `synthetic.py`, `world.py`, `prepare` for `dataset: synthetic` (needed first: the simulator's milestones 1–6 run on synthetic maps) | `datasets.synthetic.maps` train and eval folders written, previews look varied |
| D1 | Stages 1–2 + stream access | 0194 frames decoded from the URL; positions plotted from GPS |
| D2 | Stages 3–5 + their unit tests | Fit on 0194 gives a scale within 20 % of the prior and RMS ≤ 3 m |
| D3 | Stage 6 | 0194 map looks continuous |
| D4 | Stage 7–8 + round-trip test | Preview and checks written; round trip passes |
| D5 | All 15 flights | Table of checks; failed flights listed with the reason |
| D6 | Hand over to the simulator | `BoatEnv` loads area_2 + area_3 for training and area_1 for eval |

## 11. Assumptions and risks

| Assumption / risk | Effect if wrong | Mitigation |
|---|---|---|
| Camera points straight down the whole flight (checked by eye on one flight only) | Tilted frames stretch the map | Check previews; drop frames whose step scale jumps |
| Altitude constant within the kept frames | Scale varies | Altitude filter (stage 1); could scale per frame by altitude |
| Camera heading changes slowly | Fast turns blur the heading estimate | Steps during turns are untrusted and follow GPS |
| Water surface (ripples, glint) moves between frames | Weaker matches | High-pass filter, quality threshold, GPS fallback |
| Refraction makes the seafloor look ~25 % closer | None for us: scale is measured from seafloor motion against GPS, so it is already the seafloor scale | — |
| Flights over the same area are separate maps | Episodes never span two flights | Fine for now; merging maps per area is a later option |
| `reef_color` is a crude proxy | Agent learns "dark = good" | Start with `uniform` to test the pipeline end to end; hand-label a few maps |

## 12. Decisions needed from you

1. **One map per flight** (proposed) or **one merged map per area** (bigger maps, needs cross-flight alignment).
2. **Value method** to start with: `uniform`, `reef_color`, or hand-painted `file`.
3. **Flights**: the 15 above, or also the near-straight passes and the drone-with-boat videos.
4. **Train/eval split by area** as proposed (eval = area_1, three flights)?
5. Whether to try the **AMP2026 authors' own mosaics** too, by asking them by email (the paper shows OpenDroneMap results for North and South Bellairs).
6. **Boat footage order** (§13.4): realism reference first (proposed, needs no clock sync), or paired sim-vs-real views first.

## 13. Boat footage (the surface vehicle's own camera)

The boat camera shows exactly what the real BlueBoat sees, so it is the best reference for how
the simulator's camera should look. It is **not** used to build maps, for four reasons:
- **Footprint:** it sees about 1–4 m across, against 37–150 m for a drone frame.
- **Positioning:** the video has no GPS, and the GNSS log runs on another clock.
- **Scale:** it varies with water depth (1–10 m) and there is no depth sensor.
- **Amount:** only two usable videos.

### 13.1 What exists (checked 22 Dec 2026)

| Item | Facts |
|---|---|
| Camera | DJI Osmo Action 5 Pro under the hull, pointing down. 4K HEVC, 29.97 fps, plus a DJI metadata track (`djmd`, contents not yet checked; may hold camera motion) |
| Video `DJI_20260127115238_0003_D` | 17.5 min (1047.6 s), 7.2 GB. File name says 11:52:38; container time tag 16:52:38 UTC; timecode 11:47:24 |
| Video `DJI_20260127150137_0004_D` | 32.8 min (1970.4 s), 13.5 GB. Name 15:01:37; tag 20:01:38 UTC. Frames at 1, 10, 20 and 30 min show: turbid churned sand, clear sand ripples with a starfish, close-up reef, the boat on land |
| `DJI_20260128113713_0005_D` | Only the `.LRF` low-resolution copy (743 MB); no full video |
| `Boat_GNSS_Data.xlsx` | ROS position log, 43,073 fixes, **16:40:25–16:58:22 UTC** (18 min, ~40 Hz). Reported accuracy σ ≈ 0.8–1.1 m |
| Boat track in that log | 114 × 58 m, 681 m long, median speed 0.65 m/s (90th percentile 1.04 m/s). Lies almost entirely inside drone flight **0195**'s coverage (reef area_3) |
| `Boat_IMU_data.xlsx` | 10 MB, not opened yet |
| Second copy of GNSS/IMU | Under `Tracking/Single-Drone Tracking of Surface Vessel/Vessel Telemetry`, with different file sizes (3 / 9 MB): may be a different run, to check |
| Drone videos with the boat in view | 0186–0189: files named 14:53–15:09 local, each with GPS per frame |

The measured speeds also support the simulator's settings: its 1.5 m/s top speed is above
anything recorded, so it is a reasonable upper limit.

### 13.2 The timing problem

Three clocks are involved, and they do not obviously agree:
- **Boat computer** (GNSS log): Unix time, UTC.
- **Action camera:** its file name, container tag and timecode disagree with each other, by 5 h and by about 5 min.
- **Drone:** local time in the `.SRT` files.

Two readings of the timestamps:
- **If the camera's container tag is true UTC:** video 0003 runs 16:52:38–17:10:06 UTC. It overlaps
  the GNSS log for only about **6 minutes** (16:52–16:58). Video 0004 (20:01–20:34 UTC) has **no
  GNSS** in this dataset.
- **If the camera clock is an hour off:** video 0004 would overlap drone flights 0188–0189, which
  filmed the boat.

So the time offset has to be **measured from the content**, not read from the files. Three methods,
each a check on the others:
1. **Motion matching** (main method): boat speed from GNSS against how fast the seafloor moves in
   the video. Slide one series against the other and keep the offset where they agree best. Turn
   rate from the IMU against image rotation is a second, independent signal.
2. **Events:** the moment the boat leaves or reaches the shore, seen in the video (land, sudden
   turbidity) and in GNSS (position at the shore, speed starting).
3. **Drone view:** find the boat in drone videos 0186–0189, which gives the boat's position at
   known drone times. This links the drone clock to the boat track.

### 13.3 Uses, in order of priority

| # | Use | Needs sync? | Needs drone maps? | What it gives |
|---|---|---|---|---|
| U1 | **Realism reference**: a set of real boat frames sorted by condition (clear / turbid, sand / reef) | No | No | Targets for the simulator's image degradation: blur, haze and colour loss with depth, contrast, light patterns, noise. Compare image statistics of real frames and simulated crops |
| U2 | **Paired views**: for each synced boat frame, the simulated camera crop from the drone map at the same position and heading | Yes | Yes (flight 0195) | A direct measure of the sim-to-real gap. Matching the two views' scale also estimates **water depth** under the boat |
| U3 | **World-model test on real video**: feed real boat sequences, with actions estimated from GNSS speed and turning, into the DreamerV3 world model trained in the simulator | Yes | No | Whether the world model's predictions hold on real footage (handoff risk 4) |
| U4 | **Ground truth for value**: label close-up frames (live coral, sand, rubble) by hand or with an underwater coral segmenter such as Coralscapes, then place the labels on the drone map along the track | Yes | Yes | A check of the `reef_color` proxy, and better labels where the boat went. Close-up underwater views match what such segmenters were trained on |

### 13.4 Stages

| # | Stage | Input → output | Method |
|---|---|---|---|
| B1 | **Load telemetry** | `.xlsx` → `gnss.csv` (and `imu.csv`) with UTC time, east/north in metres, speed, heading from the track | Read once (needs `openpyxl`, a new dependency); same local-metres projection as the drone pipeline |
| B2 | **Sample frames** | streamed video → frames at `frame_rate_hz` (1 Hz), 640 px wide JPEG, with camera time | Same streaming decoder as stage 2. Flags per frame: out of water / on land, turbid (low contrast), blurred |
| B3 | **Measure offset** | GNSS speed + image motion speed → clock offset, confidence | Phase correlation between consecutive frames (stage 3 code) gives image speed in pixels/s. Cross-correlate its normalised curve with GNSS speed over a range of offsets. Check against shore events |
| B4 | **Attach positions** | frames + offset + GNSS → each frame with UTC time, position, heading, speed | Interpolate GNSS at each frame's corrected time; frames outside the GNSS window get none |
| B5 | **Realism set** (U1) | flagged frames → curated folder by condition | Rule-based sort using the flags, then a quick look by eye |
| B6 | **Paired views** (U2) | positioned frames + drone map → pairs | Render the simulator camera at each pose; search scale (depth) and a small heading correction to best match the real frame |

Output folder, in the same `processed_dir`:
```
<processed_dir>/amp2026_boat/<video>/
  frames/000123.jpg  sampled frames
  frames.csv         camera time, UTC time, lat, lon, east, north, heading, speed, flags
  sync.yaml          offset, method, correlation peak, agreement between methods
  gnss.csv, imu.csv  converted telemetry
  pairs/             (B6) real frame, simulated crop, fitted depth
```
Expected size: about 3,000 frames at 1 Hz × ~50 kB ≈ 150 MB for both videos.

Config: block `datasets.amp2026_boat` in `data.yaml`:
- video names
- telemetry paths
- `frame_rate_hz`
- quality-flag thresholds
- offset search range and step
- the drone map to pair with (`DJI_20260127151830_0195_D`)

Code: `boatsim/data/boat_footage.py` (B1–B5) and `boatsim/tools/paired_views.py` (B6).
It reuses `video.py`, `srt.py` (projection) and `registration.py` (phase correlation).

### 13.5 Validation

| Check | Pass when |
|---|---|
| Offset from motion matching | Clear single peak; agrees with the shore-event offset within ~2 s |
| Positions make sense | Frames classed as reef by eye fall on reef in the drone map more often than chance |
| Depth from paired views | Within 1–10 m and smooth along the track |
| Realism set | Covers clear and turbid water, sand and reef, each with enough frames (≥ 50) |

### 13.6 Milestones

| # | Deliverable | Depends on |
|---|---|---|
| BF1 | B1 + B2: telemetry converted, frames sampled and flagged | Nothing; can run alongside D1–D3 |
| BF2 | B5: realism set; compare with simulated crops, set `camera.degrade` values | BF1 and the simulator's camera |
| BF3 | B3 + B4: clock offset for video 0003, positioned frames | BF1 |
| BF4 | B6: paired views on flight 0195 | BF3 and D5 (drone maps) |
| BF5 | U3: world-model test on real sequences | BF3 and a trained DreamerV3 model |
| BF6 | U4: value ground truth along the track | BF3 and D5 |

### 13.7 Risks

| Risk | Effect | Mitigation |
|---|---|---|
| GNSS overlaps video 0003 by only ~6 min, and video 0004 not at all | Few positioned frames | U1 needs no positions. Check the second GNSS copy under `Tracking/`. Find the boat in drone videos 0186–0189 for 0004 |
| Camera tilts with waves | Paired views misalign | Allow a small tilt in the B6 search; drop frames with large mismatch |
| No depth sensor | Unknown scale per frame | Estimate depth in B6; otherwise use only frame statistics (U1) |
| The metadata track (`djmd`) format is undocumented | Lose possible camera motion data | Not required; GNSS and IMU suffice |

## Appendix: architecture (Mermaid)

```mermaid
flowchart TB
  subgraph SRC[Sources]
    HF[AMP2026 on Hugging Face]
    SYN[Synthetic generator]
    OWN[Your own map folders]
  end
  subgraph PIPE[boatsim.data.prepare]
    S1[1 Index and select<br/>.SRT → frames, GPS, altitude]
    S2[2 Decode<br/>stream MP4 → grey + colour frames]
    S3[3 Register<br/>phase correlation → pixel steps]
    S4[4 Fit heading and scale<br/>GPS step ≈ a · image step]
    S5[5 Fuse track<br/>least squares, images + GPS]
    S6[6 Mosaic<br/>centre-weighted blend]
    S7[7 Value layer<br/>uniform / reef_color / file]
    S8[8 Save and report]
  end
  HF -- ".SRT (in memory)" --> S1
  HF -- ".MP4 (streamed)" --> S2
  S1 -- "frame ids, GPS, altitude" --> S2
  S2 -- "grey frames" --> S3
  S3 -- "pixel steps, quality" --> S4
  S4 -- "steps in metres, heading" --> S5
  S5 -- "position + heading per frame" --> S6
  S2 -- "colour frames" --> S6
  S6 -- "rgb, mask" --> S7
  S7 -- "value" --> S8
  OWN -- "rgb, mask" --> S7
  SYN -- "rgb, mask, exact value" --> S8
  S8 --> OUT[(processed/dataset/map/<br/>rgb · mask · value · meta · preview)]
  OUT -- "loaded per episode" --> ENV[BoatEnv]

  subgraph BOAT[Boat footage, §13]
    BV[Boat camera videos<br/>0003, 0004]
    BT[Boat GNSS + IMU .xlsx]
    B1[B1 Load telemetry]
    B2[B2 Sample + flag frames]
    B3[B3 Measure clock offset<br/>GNSS speed vs image speed]
    B4[B4 Attach positions]
    B5[B5 Realism set]
    B6[B6 Paired views]
  end
  BT --> B1
  BV -- "streamed" --> B2
  B1 -- "speed over time" --> B3
  B2 -- "image speed over time" --> B3
  B3 -- "offset" --> B4
  B1 --> B4
  B2 -- "flagged frames" --> B5
  B5 -- "targets for camera.degrade" --> ENV
  B4 -- "frames with pose" --> B6
  OUT -- "map of flight 0195" --> B6
```
