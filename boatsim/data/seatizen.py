"""Seatizen Atlas -> simulator map folders (data plan §3-§7, stages S1-S9).

S1 index      every drone flight with an orthophoto, its boat sessions matched by position and
              date (not by site name), and the flights kept by drone_flights.mode
S2 labels     each boat session's METADATA.zip -> frame table (boat_labels.py)
S3 depth      raw echosounder depth per frame (depth.py)
S4 ortho      the orthophoto member of the drone zip, fetched whole (zenodo.py)
S5 project    frames and orthophoto on a north-up grid in the orthophoto's CRS (ortho.py)
S6 align      drone vs boat shift (align.py)
S7 value      coral value and depth layers (value.py)
S8 tile       tiles that hold a usable survey window (tiles.py)
S9 save       the simulator's WorldMap.save (rgb.jpg, mask, value, depth.png, meta), boat tracks
              drawn on the preview, stage checks in meta.yaml

Outputs: <processed_dir>/seatizen/<SITE>/<flight>_<tile>/ (data plan §6), eligible.csv (S1) and
report.csv (one row per flight built). Working files (frame tables, outlines, per-tile imaged
masks) go to <work_dir>/seatizen/, fetched files to <raw_dir>/seatizen/ and
<zenodo.cache_dir>/.
"""

import datetime
import json
import math
import pathlib
import shutil
import time
import types

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw
from rasterio.warp import transform as crs_transform

from boatsim.config import plain
from boatsim.data import align as align_mod
from boatsim.data import boat_labels, depth as depth_mod, ortho, tiles as tiles_mod
from boatsim.data import value as value_mod
from boatsim.data.zenodo import Zenodo, ZenodoError
from boatsim.maps import try_window
from boatsim.world import WorldMap

DATASET = 'seatizen'
_BAD_ATLAS = ('Useless', 'Blurred')  # Atlas 0/1 predictions used to drop frames in S1


def site_code(session):
  """Drone or boat site code from a session name, upper case (REU-ST-LEU, SYC-ALDABRA-ARM01)."""
  return session.split('_')[1].upper()


def name_date(session):
  return datetime.date(int(session[:4]), int(session[4:6]), int(session[6:8]))


def _zipinfo(d):
  return types.SimpleNamespace(**d)


def _zipinfo_dict(i):
  return dict(filename=i.filename, header_offset=i.header_offset, compress_size=i.compress_size,
              file_size=i.file_size, compress_type=i.compress_type, CRC=i.CRC)


class Builder:

  def __init__(self, cfg, log=print):
    self.cfg = cfg
    self.s = cfg.datasets.seatizen
    self.log = log
    self.z = Zenodo(self.s.zenodo, log)
    self.cache = pathlib.Path(self.s.zenodo.cache_dir)
    self.out_root = pathlib.Path(cfg.paths.processed_dir) / DATASET
    self.raw = pathlib.Path(cfg.paths.raw_dir) / DATASET
    self.work = pathlib.Path(cfg.paths.work_dir) / DATASET
    for p in (self.out_root, self.raw, self.work / 'frames', self.work / 'flights'):
      p.mkdir(parents=True, exist_ok=True)
    self._xy_cache = {}

  # ======================================================================== S1: index

  def atlas_file(self, name):
    """A file of the Atlas index record, fetched once to <cache_dir>/atlas/."""
    out = self.cache / 'atlas' / name
    if out.exists():
      return out
    for v in self.z.versions(self.s.zenodo.index_record):
      if name in v['files']:
        f = v['files'][name]
        self.log(f'S1: fetching {name} ({f["size"] / 2**20:.0f} MiB) from record {v["id"]}')
        return self.z.fetch_file(f['url'], out, f['size'])
    raise ZenodoError(f'{name} not in Atlas record {self.s.zenodo.index_record}')

  def sessions(self):
    d = pd.read_csv(self.atlas_file(self.s.zenodo.index_file))
    d['site'] = d.session_name.map(site_code)
    d['platform'] = d.session_name.str.split('_').str[2].str.split('-').str[0]
    return d

  def drone_sessions(self, sites=None, flights=None):
    d = self.sessions()
    d = d[d.platform == self.s.drone_platform]
    want = sites if sites else self.s.process.sites
    if want != 'all':
      want = [str(x).upper() for x in (want if isinstance(want, (list, tuple)) else [want])]
      d = d[d.site.isin(want)]
    excl = {str(x).upper() for x in self.s.process.exclude or []}
    d = d[~d.site.isin(excl) & ~d.session_name.str.upper().isin(excl)]
    if flights:
      d = d[d.session_name.isin(flights)]
    return d.sort_values('session_name')

  def locate_ortho(self, row):
    """Which Zenodo version, zip and member hold this flight's orthophoto (cached)."""
    fdir = self.work / 'flights' / row.session_name
    fdir.mkdir(parents=True, exist_ok=True)
    path = fdir / 'ortho_location.json'
    if path.exists():
      return json.loads(path.read_text())
    found = None
    versions = self.z.versions(row.session_doi)
    for cand in self.s.drone_files.orthophoto:
      for v in versions:  # newest first; C5: one version per flight holds it
        if cand.zip not in v['files']:
          continue
        f = v['files'][cand.zip]
        members = self.z.zip_members(f['url'], f['size'])
        hit = [i for n, i in members.items() if n.endswith(cand.member)]
        if hit:
          found = dict(version_id=v['id'], version=v['version'], created=v['created'],
                       zip=cand.zip, url=f['url'], zip_size=f['size'],
                       member=_zipinfo_dict(hit[0]))
          break
      if found:
        break
    loc = found or dict(missing=True, versions=[v['id'] for v in versions])
    path.write_text(json.dumps(loc, indent=1))
    return loc

  def outline(self, name, loc):
    """Header and alpha outline of the orthophoto from the start of the member (cached)."""
    fdir = self.work / 'flights' / name
    hpath, apath = fdir / 'ortho_header.json', fdir / 'outline_alpha.npy'
    if hpath.exists() and apath.exists():
      return json.loads(hpath.read_text()), np.load(apath)
    info = _zipinfo(loc['member'])
    tmp = fdir / 'head.tif'
    for mb in self.s.drone_files.outline_fetch_mb:
      tmp.write_bytes(self.z.fetch_member_head(loc['url'], info, mb * 2**20))
      try:
        head = ortho.read_header(tmp)
        alpha, tr = ortho.read_outline(tmp)
      except Exception as e:  # noqa: BLE001 (header not complete yet: fetch more)
        self.log(f'  {name}: header not readable from {mb} MiB ({e}); fetching more')
        continue
      if alpha is not None:
        head['outline_transform'] = list(tr)[:6]
        hpath.write_text(json.dumps(head, indent=1))
        np.save(apath, alpha)
        tmp.unlink()
        return head, alpha
    tmp.unlink(missing_ok=True)
    raise ZenodoError(f'{name}: no complete overview in the first '
                      f'{self.s.drone_files.outline_fetch_mb[-1]} MiB')

  def atlas_frames(self):
    """Usable boat frames from the Atlas index (for S1 pairing only): position, session, date."""
    if hasattr(self, '_atlas_frames'):
      return self._atlas_frames
    import pyarrow.parquet as pq
    img = pq.read_table(self.atlas_file(self.s.zenodo.images_file), columns=[
        'FileName', 'relative_file_path', 'GPSLatitude', 'GPSLongitude', 'GPSFix']).to_pandas()
    img['session'] = img.relative_file_path.fillna('').str.split('/').str[0]
    tag = f'_{self.s.boat_platform}-'
    img = img[img.session.str.contains(tag, regex=False)]
    img = img[img.GPSFix.isin(list(self.s.labels.allowed_fix))].dropna(
        subset=['GPSLatitude', 'GPSLongitude'])
    pred = pq.read_table(self.atlas_file(self.s.zenodo.predictions_file),
                         columns=['FileName', *_BAD_ATLAS]).to_pandas()
    pred['bad'] = pred[list(_BAD_ATLAS)].max(axis=1) > 0
    img = img.merge(pred[['FileName', 'bad']], on='FileName', how='inner')
    img = img[~img.bad].drop(columns=['bad', 'relative_file_path'])
    img['date'] = img.session.str[:8]
    self._atlas_frames = img.reset_index(drop=True)
    self.log(f'S1: {len(img):,} usable boat frames in the Atlas index, '
             f'{img.session.nunique()} boat sessions')
    return self._atlas_frames

  def _xy(self, crs):
    if crs not in self._xy_cache:
      f = self.atlas_frames()
      e, n = crs_transform('EPSG:4326', crs, f.GPSLongitude.to_numpy(),
                           f.GPSLatitude.to_numpy())
      self._xy_cache[crs] = (np.asarray(e), np.asarray(n))
    return self._xy_cache[crs]

  @staticmethod
  def inside_outline(east, north, alpha, transform6):
    from affine import Affine
    inv = ~Affine(*transform6)
    c, r = inv * (np.asarray(east), np.asarray(north))
    h, w = alpha.shape
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    out = np.zeros(len(ok), bool)
    out[ok] = alpha[r[ok].astype(int), c[ok].astype(int)]
    return out

  def count_windows(self, east, north, alpha, transform6):
    """Labelled area and non-overlapping windows of world.area_m that are
    >= drone_flights.window_labelled_frac labelled and inside the orthophoto."""
    g = self.s.drone_flights.grid_m
    area = self.cfg.world.area_m
    x0, y1 = east.min() - area, north.max() + area
    grid = ortho.Grid('', x0, y1, g, int((north.max() + area - (north.min() - area)) / g) + 1,
                      int((east.max() + area - x0) / g) + 1)
    c, r = grid.to_px(east, north)
    lab = value_mod.known_area(c, r, (grid.height, grid.width),
                               self.s.value.max_gap_m / g)
    jj, ii = np.meshgrid(np.arange(grid.width), np.arange(grid.height))
    inside = self.inside_outline(x0 + (jj.ravel() + .5) * g, y1 - (ii.ravel() + .5) * g,
                                 alpha, transform6).reshape(lab.shape)
    both = lab & inside
    k = int(round(area / g))
    hh, ww = (grid.height // k) * k, (grid.width // k) * k
    frac = both[:hh, :ww].reshape(hh // k, k, ww // k, k).mean(axis=(1, 3))
    return (float(both.sum() * g * g),
            int((frac >= self.s.drone_flights.window_labelled_frac).sum()))

  def index(self, sites=None, flights=None):
    """S1. Returns one dict per drone flight (eligible or not) and writes eligible.csv."""
    drones = self.drone_sessions(sites, flights)
    self.log(f'S1: {len(drones)} drone flights to look at')
    boats = self.sessions()
    boat_doi = dict(zip(boats.session_name, boats.session_doi))
    frames = self.atlas_frames()
    max_days = self.s.labels.max_days_from_flight
    dfl = self.s.drone_flights
    rows = []
    for row in drones.itertuples():
      name = row.session_name
      out = dict(flight=name, site=row.site, date=str(name_date(name)), doi=row.session_doi,
                 eligible=False, reason='')
      try:
        loc = self.locate_ortho(row)
      except ZenodoError as e:
        rows.append(dict(out, reason=f'zenodo error: {e}'))
        self.log(f'  {name}: {e}')
        continue
      if loc.get('missing'):
        rows.append(dict(out, reason='no orthophoto on Zenodo'))
        self.log(f'  {name}: no orthophoto')
        continue
      head, alpha = self.outline(name, loc)
      crs = head['crs']
      east, north = self._xy(crs)
      inside = self.inside_outline(east, north, alpha, head['outline_transform'])
      sel = np.flatnonzero(inside)
      if max_days is not None and len(sel):
        dates = frames.date.to_numpy()[sel]
        gap = {d: abs((name_date(d) - name_date(name)).days) for d in set(dates)}
        sel = sel[np.array([gap[d] for d in dates]) <= max_days]
      sess = sorted(set(frames.session.to_numpy()[sel]))
      out.update(crs=crs, cm_px=round(head['res'][0] * 100, 2),
                 ortho_version=loc['version_id'],
                 ortho_gb=round(loc['member']['compress_size'] / 1e9, 2),
                 sessions=len(sess), boat_sessions=' '.join(sess),
                 frames=int(len(sel)))
      if not len(sel):
        rows.append(dict(out, labelled_ha=0.0, windows=0,
                         reason='no usable boat frame inside within max_days_from_flight'))
        self.log(f'  {name}: no boat frames')
        continue
      lab_m2, nwin = self.count_windows(east[sel], north[sel], alpha, head['outline_transform'])
      out.update(labelled_ha=round(lab_m2 / 1e4, 2), windows=nwin)
      missing_doi = [s for s in sess if s not in boat_doi]
      if missing_doi:
        out['reason'] = f'boat sessions not in the index: {missing_doi}'
      if dfl.mode == 'windows':
        ok = nwin >= dfl.min_windows
        if not ok:
          out['reason'] = f'{nwin} windows < drone_flights.min_windows {dfl.min_windows}'
      elif dfl.mode == 'list':
        ok = name in (dfl.list or [])
        if not ok:
          out['reason'] = 'not in drone_flights.list'
      else:
        raise ValueError(f"drone_flights.mode must be 'windows' or 'list', got {dfl.mode!r}")
      out['eligible'] = bool(ok and not missing_doi)
      out['session_dois'] = {s: boat_doi.get(s) for s in sess}
      rows.append(out)
      self.log(f'  {name}: {len(sess)} boat sessions, {len(sel):,} frames, '
               f'{out["labelled_ha"]} ha, {nwin} windows -> '
               f'{"eligible" if out["eligible"] else out["reason"]}')
    table = pd.DataFrame([{k: v for k, v in r.items() if k != 'session_dois'} for r in rows])
    if not sites and not flights:
      table.to_csv(self.out_root / 'eligible.csv', index=False)
    else:
      table.to_csv(self.work / 'eligible_last_run.csv', index=False)
    return rows

  # ======================================================================== S2-S3

  def metadata_zip(self, session, doi):
    out = self.cache / 'metadata' / f'{session}.zip'
    if out.exists() and boat_labels.has_scores(out):
      return out
    name = self.s.boat_files.metadata_zip
    versions = [v for v in self.z.versions(doi) if name in v['files']]
    # Prefer processed versions: raw ones hold no predictions.
    versions.sort(key=lambda v: 'PROCESSED' not in v['version'].upper())
    for v in versions:
      f = v['files'][name]
      self.z.fetch_file(f['url'], out, f['size'])
      if boat_labels.has_scores(out):
        return out
      out.unlink()
    raise ZenodoError(f'{session}: no {name} with {boat_labels.SCORES} in any version')

  def session_frames(self, session, doi):
    """S2 frame table of one session (cached as parquet), with 'drop' set by labels.*."""
    path = self.work / 'frames' / f'{session}.parquet'
    if path.exists():
      frames = pd.read_parquet(path)
    else:
      frames = boat_labels.read_session(self.metadata_zip(session, doi), session)
      frames.to_parquet(path)
    return boat_labels.filter_frames(frames, self.s.labels)

  # ======================================================================== S4

  def ortho_path(self, name):
    return self.raw / name / 'odm_orthophoto.tif'

  def fetch_ortho(self, name, loc):
    out = self.ortho_path(name)
    info = _zipinfo(loc['member'])
    if out.exists() and out.stat().st_size == info.file_size:
      return out
    self.log(f'S4: fetching orthophoto of {name}: {info.compress_size / 2**30:.2f} GiB '
             '(Zenodo ~1.5 MB/s)')
    t0 = time.time()
    self.z.fetch_member(loc['url'], info, out, self.s.zenodo.chunk_mb)
    self.log(f'S4: {name} fetched in {(time.time() - t0) / 60:.0f} min')
    return out

  # ======================================================================== per flight

  def build_flight(self, fl, only_value=False):
    """S2-S9 for one eligible flight. Returns its report row."""
    name, site, crs = fl['flight'], fl['site'], fl['crs']
    s, cfg = self.s, self.cfg
    fdate = name_date(name)
    rep = dict(flight=name, site=site, crs=crs, flags=[])
    loc = json.loads((self.work / 'flights' / name / 'ortho_location.json').read_text())
    head = json.loads((self.work / 'flights' / name / 'ortho_header.json').read_text())
    alpha = np.load(self.work / 'flights' / name / 'outline_alpha.npy')
    tcrs = ortho.target_crs(s.projection, crs)

    # --- S2 + S3: frames of the paired sessions
    tables, per_session = [], {}
    for sess, doi in fl['session_dois'].items():
      fr = self.session_frames(sess, doi)
      counts = boat_labels.drop_counts(fr)
      fr = fr[fr['drop'] == ''].copy()
      fr['depth_m'] = depth_mod.frame_depth(fr, s.depth)
      per_session[sess] = dict(doi=doi, date=str(name_date(sess)),
                               days_from_flight=abs((name_date(sess) - fdate).days),
                               frames=counts, depth_m=_range(fr.depth_m),
                               frames_without_depth=int(fr.depth_m.isna().sum()))
      if counts.get('kept', 0) < s.qc.min_frames_per_session:
        rep['flags'].append(f'few_frames:{sess}')
      tables.append(fr)
    frames = pd.concat(tables, ignore_index=True)
    e, n = crs_transform('EPSG:4326', tcrs, frames.GPSLongitude.to_numpy(),
                         frames.GPSLatitude.to_numpy())
    frames['east'], frames['north'] = np.asarray(e), np.asarray(n)
    if tcrs != crs:
      oe, on = crs_transform('EPSG:4326', crs, frames.GPSLongitude.to_numpy(),
                             frames.GPSLatitude.to_numpy())
    else:
      oe, on = frames.east, frames.north
    frames = frames[self.inside_outline(oe, on, alpha, head['outline_transform'])].copy()
    frames['score'] = value_mod.coral_score(frames, s.value)
    frames['value'] = value_mod.frame_value(frames, s.value)
    rep.update(sessions=per_session, frames_inside=int(len(frames)),
               coral_share_frames=float(frames.value.mean()) if len(frames) else 0.0)
    self.log(f'S2: {name}: {len(frames):,} usable frames inside the orthophoto from '
             f'{len(per_session)} sessions, coral in {rep["coral_share_frames"]:.0%}')
    if not len(frames):
      rep['flags'].append('no_frames')
      return rep

    # --- S4 + S5 header checks
    tif = self.ortho_path(name)
    have_tif = tif.exists() and tif.stat().st_size == loc['member']['file_size']
    if not only_value or not have_tif:
      if only_value:
        self.log(f'  {name}: orthophoto not in raw_dir; --only-value reuses the saved tiles')
      else:
        tif = self.fetch_ortho(name, loc)
        have_tif = True
    native = float(max(head['res']))
    ratio = native / s.projection.m_per_px
    rep.update(native_m_per_px=native, native_ratio=round(ratio, 3))
    if ratio > s.projection.max_native_ratio:
      rep['flags'].append('coarse_orthophoto')

    # --- S6 align
    shift_path = self.work / 'flights' / name / 'align.json'
    if have_tif:
      rep['align'] = self.align(tif, tcrs, frames)
      shift_path.write_text(json.dumps(rep['align'], indent=1))
    elif shift_path.exists():
      rep['align'] = json.loads(shift_path.read_text())
    else:
      rep['align'] = dict(applied=False, dx_m=0.0, dy_m=0.0, reason='no_orthophoto')
    a = rep['align']
    if not a['applied']:
      rep['flags'].append(f'align_{a["reason"]}')
    frames['east'] += a['dx_m']
    frames['north'] += a['dy_m']

    # --- S7-S9 per tile
    rep['tiles'] = self.build_tiles(fl, frames, tif if have_tif else None, tcrs, rep)
    return rep

  def align(self, tif, tcrs, frames):
    acfg = self.s.align
    rng = np.random.default_rng(acfg.seed)
    fr = frames
    if len(fr) > acfg.max_frames:
      fr = fr.iloc[np.sort(rng.choice(len(fr), acfg.max_frames, replace=False))]
    if len(fr) < acfg.min_frames:
      return dict(applied=False, dx_m=0.0, dy_m=0.0, reason='too_few_frames',
                  frames=int(len(fr)))
    pad = acfg.search_m + acfg.background_m
    g = acfg.grid_m
    left, top = fr.east.min() - pad, fr.north.max() + pad
    grid = ortho.Grid(tcrs, left, top, g,
                      int(math.ceil((top - (fr.north.min() - pad)) / g)),
                      int(math.ceil((fr.east.max() + pad - left) / g)))
    t0 = time.time()
    rgb, imaged = ortho.read_on_grid(tif, grid, self.s.projection.ortho_resampling)
    feat = align_mod.difference_map(rgb, imaged, g, acfg)
    c, r = grid.to_px(fr.east.to_numpy(), fr.north.to_numpy())
    dx, dy, corr = align_mod.correlate_shifts(feat, c, r, fr.score.to_numpy(np.float32), g,
                                              acfg.search_m, acfg.step_m)
    out = align_mod.pick_shift(dx, dy, corr, acfg)
    out['frames'] = int(len(fr))
    self.log(f'S6: shift {out.get("best_dx_m")}, {out.get("best_dy_m")} m, r {_fmt(out.get("r_best"))} '
             f'(at 0: {_fmt(out.get("r_zero"))}), peak ratio {_fmt(out.get("peak_ratio"))} -> '
             f'{"applied" if out["applied"] else out["reason"]} ({time.time() - t0:.0f} s)')
    return out

  def build_tiles(self, fl, frames, tif, tcrs, rep):
    s, cfg = self.s, self.cfg
    name, site = fl['flight'], fl['site']
    m = float(s.projection.m_per_px)
    ts = s.tiles
    size_px = int(round(ts.size_m / m))
    size_m = size_px * m
    footprint_max = max(cfg.camera.get('footprint_range_m', [cfg.camera.footprint_m])[-1],
                        cfg.camera.footprint_m)
    need = tiles_mod.min_tile_m(cfg.world, footprint_max)
    if size_m < need:
      rep['flags'].append(f'tile_smaller_than_{need:.1f}m')
    gap, vg = s.value.max_gap_m, s.value.grid_m
    reach = gap + 4 * max(s.value.splat_sigma_m, s.depth.splat_sigma_m)
    origins = tiles_mod.tile_origins(frames.east.min() - gap, frames.north.min() - gap,
                                     frames.east.max() + gap, frames.north.max() + gap,
                                     ts.size_m, ts.overlap_m)  # grid from the config value,
                                     # not the pixel-rounded size_m, so corners stay on it
    site_dir = self.out_root / site
    work = self.work / 'flights' / name / 'tiles'
    work.mkdir(parents=True, exist_ok=True)
    old = {p.name for p in site_dir.glob(f'{name}_*')} if site_dir.exists() else set()
    if tif is None:  # --only-value without the orthophoto: only tiles saved before
      origins = [o for o in origins if f'{name}_{_tile_id(*o)}' in old]
    rng = np.random.default_rng(ts.check_seed)
    kept, dropped, built = [], 0, set()
    E, N = frames.east.to_numpy(), frames.north.to_numpy()
    for left, top in origins:
      tid = _tile_id(left, top)
      sel = ((E >= left - reach) & (E < left + size_m + reach)
             & (N <= top + reach) & (N > top - size_m - reach))
      if not sel.any():
        continue
      grid = ortho.Grid(tcrs, left, top, m, size_px, size_px)
      cgrid = grid.coarse(vg)
      fr = frames[sel]
      cc, cr = cgrid.to_px(fr.east.to_numpy(), fr.north.to_numpy())
      known_c = value_mod.known_area(cc, cr, (cgrid.height, cgrid.width), gap / vg)
      # Quick reject on the coarse known area (mapped is never larger than known), so the
      # orthophoto is read only for tiles that might pass.
      ok, _, _ = tiles_mod.best_window(known_c, vg, cfg.world.area_m, cfg.world.min_mapped_frac,
                                       ts.check_tries, cfg.world.random_rotation, rng, stride=2)
      if not ok:
        dropped += 1
        continue
      folder = site_dir / f'{name}_{tid}'
      if tif is not None:
        rgb, imaged = ortho.read_on_grid(tif, grid, s.projection.ortho_resampling)
        rgb_bytes = None
      else:
        rgb, imaged, rgb_bytes = self._reuse_tile(folder, work / f'{tid}_imaged.png')
      val_c, _ = value_mod.splat(cc, cr, fr.value.to_numpy(np.float64),
                                 known_c.shape, s.value.splat_sigma_m / vg)
      dmask = fr.depth_m.notna().to_numpy()
      dep_c, dw = value_mod.splat(cc[dmask], cr[dmask], fr.depth_m.to_numpy(np.float64)[dmask],
                                  known_c.shape, s.depth.splat_sigma_m / vg)
      known = value_mod.to_fine(known_c, vg, (size_px, size_px), m, order=0)
      value = np.clip(value_mod.to_fine(val_c, vg, (size_px, size_px), m), 0, 1)
      depth = value_mod.to_fine(np.where(dw > 1e-6, dep_c, np.nan), vg,
                                (size_px, size_px), m, order=0)
      if s.value.unknown_as == 'unmapped':
        mapped = imaged & known
      elif s.value.unknown_as == 'zero':
        mapped = imaged
      else:
        raise ValueError("value.unknown_as must be 'unmapped' or 'zero'")
      value = np.where(mapped & known, value, 0).astype(np.float32)
      depth = np.where(mapped & known, depth, np.nan)
      # Final check: the simulator's own reset search (boatsim.maps.try_window).
      world = WorldMap.from_arrays(rgb, m, mapped, value, None, depth)
      win = try_window(cfg, world, folder.name, rng)
      if win is None:
        dropped += 1
        continue
      frac = float(win.inner(win.mapped).mean())
      if tif is not None:
        Image.fromarray(imaged.astype(np.uint8) * 255).save(work / f'{tid}_imaged.png',
                                                           optimize=True)
      in_tile = ((E >= left) & (E < left + size_m) & (N <= top) & (N > top - size_m))
      meta = self._meta(fl, rep, grid, frames[in_tile], mapped, value, depth, frac)
      world.meta = meta
      self.save_tile(folder, world, frames[in_tile], grid, rgb_bytes)
      built.add(folder.name)
      kept.append(dict(tile=folder.name, best_window_mapped=round(frac, 3),
                       coral_share=meta['checks']['coral_share_of_mapped'],
                       flags=meta['flags']))
    for stale in old - built:  # tiles of an earlier run that no longer pass
      shutil.rmtree(site_dir / stale)
    self.log(f'S8: {name}: {len(kept)} tiles kept, {dropped} dropped '
             f'(of {len(origins)} on the grid; {len(old - built)} old tiles removed)')
    rep['tiles_kept'], rep['tiles_dropped'] = len(kept), dropped
    return kept

  def _reuse_tile(self, folder, imaged_path):
    for fname in ('rgb.jpg', 'rgb.png'):
      if (folder / fname).exists():
        data = (folder / fname).read_bytes()
        rgb = np.array(Image.open(folder / fname).convert('RGB'))
        imaged = np.array(Image.open(imaged_path)) > 127
        return rgb, imaged, (fname, data)
    raise FileNotFoundError(f'{folder}: no rgb to reuse and no orthophoto in raw_dir')

  def _meta(self, fl, rep, grid, fr, mapped, value, depth, frac):
    s = self.s
    m2 = float(grid.m_per_px ** 2)
    mapped_m2 = float(mapped.sum() * m2)
    coral = float(value[mapped].mean()) if mapped.any() else 0.0
    flags = list(rep['flags'])
    if coral < s.qc.min_coral_share:
      flags.append('low_coral_share')
    sessions = sorted(fr.session.unique())
    return dict(
        dataset=DATASET,
        source='Seatizen Atlas (Ifremer), Contini et al., Scientific Data 12:67 (2025), CC BY 4.0',
        site=fl['site'], flight=fl['flight'], flight_date=fl['date'], flight_doi=fl['doi'],
        ortho_version_id=rep.get('ortho_version', fl.get('ortho_version')),
        crs=grid.crs, top_left_m=[grid.left, grid.top],
        size_m=[grid.width * grid.m_per_px, grid.height * grid.m_per_px],
        boat_sessions={x: dict(rep['sessions'][x], frames_in_tile=int((fr.session == x).sum()))
                       for x in sessions},
        align=rep['align'],
        checks=dict(native_m_per_px=rep.get('native_m_per_px'),
                    native_ratio=rep.get('native_ratio'),
                    best_window_mapped=round(frac, 4),
                    mapped_m2=round(mapped_m2, 1),
                    frames_in_tile=int(len(fr)),
                    coral_share_of_mapped=round(coral, 4),
                    depth_m=_range(depth[np.isfinite(depth)]) if np.isfinite(depth).any()
                    else None),
        flags=flags,
        settings=dict(labels=plain(s.labels), value=plain(s.value), depth=plain(s.depth),
                      projection=plain(s.projection), align=plain(s.align),
                      tiles=plain(s.tiles),
                      world=dict(area_m=self.cfg.world.area_m,
                                 min_mapped_frac=self.cfg.world.min_mapped_frac)),
        built=datetime.date.today().isoformat(),
    )

  def save_tile(self, folder, world, fr, grid, rgb_bytes=None):
    """S9: the simulator's own WorldMap.save (rgb.jpg/png, mask, value, depth.png, meta,
    preview; env plan §12.2 C, J), then the boat tracks drawn on the preview."""
    out = self.cfg.output
    rgb = world.rgb
    world.save(folder, out)
    if rgb_bytes is not None:  # --only-value: keep the original image bytes (no re-encoding)
      for other in ('rgb.jpg', 'rgb.png'):
        (folder / other).unlink(missing_ok=True)
      (folder / rgb_bytes[0]).write_bytes(rgb_bytes[1])
    prev = world.preview(out.preview_px, out.preview_value_opacity, out.preview_unmapped_grey)
    scale = prev.size[1] / rgb.shape[0]
    c, r = grid.to_px(fr.east.to_numpy(), fr.north.to_numpy())
    draw = ImageDraw.Draw(prev)
    half = prev.size[0] // 2
    pts = list(zip(c * scale, r * scale))
    colour = tuple(out.preview_track_rgb)
    for x0 in (0, half):
      draw.point([(x + x0, y) for x, y in pts], fill=colour)
    prev.save(folder / 'preview.jpg', quality=out.preview_jpeg_quality)


def _tile_id(left, top):
  return f'e{int(round(left))}_n{int(round(top))}'


def _range(x):
  x = np.asarray(x, np.float64)
  x = x[np.isfinite(x)]
  if not len(x):
    return None
  return [round(float(v), 3) for v in np.percentile(x, [0, 10, 50, 90, 100])]


def _fmt(x):
  return 'n/a' if x is None else f'{x:.2f}'
