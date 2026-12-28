"""Data pipeline unit tests (data plan §10). Network tests run only with BOATSIM_NET=1."""

import os
import pathlib
import types
import zipfile

import numpy as np
import pandas as pd
import pytest
from rasterio.warp import transform as crs_transform

from boatsim.config import Config
from boatsim.data import align, boat_labels, ortho, tiles, value

CACHE = pathlib.Path('/var/tmp/landauro/data/boatsim/zenodo_cache')


def test_projection_round_trip():
  lat, lon = np.array([-21.1027, -21.15]), np.array([55.2426, 55.28])
  e, n = crs_transform('EPSG:4326', 'EPSG:32740', lon, lat)
  lon2, lat2 = crs_transform('EPSG:32740', 'EPSG:4326', e, n)
  e2, n2 = crs_transform('EPSG:4326', 'EPSG:32740', lon2, lat2)
  assert np.allclose(e, e2, atol=1e-3) and np.allclose(n, n2, atol=1e-3)


def test_grid_pixels():
  g = ortho.Grid('EPSG:32740', 1000.0, 2000.0, 0.5, 10, 20)
  c, r = g.to_px([1000.25, 1009.75], [1999.75, 1995.25])
  assert np.allclose(c, [0.5, 19.5]) and np.allclose(r, [0.5, 9.5])
  assert g.coarse(1.0).width == 10 and g.coarse(1.0).height == 5


def test_splat_mean_and_known_area():
  shape = (200, 200)
  cols = np.array([50.5, 110.5])
  rows = np.array([100.5, 100.5])
  mean, w = value.splat(cols, rows, np.array([1.0, 0.0]), shape, sigma_px=10)
  assert mean[100, 50] == pytest.approx(1.0, abs=1e-2)
  assert mean[100, 110] == pytest.approx(0.0, abs=1e-2)
  assert mean[100, 80] == pytest.approx(0.5, abs=1e-3)   # halfway: equal weights
  assert mean[10, 10] == 0 and w[10, 10] == 0            # beyond 4 sigma: no weight
  known = value.known_area(cols, rows, shape, max_gap_px=15)
  assert known[100, 64] and not known[100, 66]           # 15 px from the point at col 50
  assert not known[100, 80]


def test_to_fine_matches_constant_and_ramp():
  coarse = np.tile(np.arange(10, dtype=np.float32), (10, 1))   # value = coarse column index
  fine = value.to_fine(coarse, 1.0, (30, 30), 1 / 3)
  # Fine pixel centre j -> coarse coordinate (j + .5)/3 - .5
  want = np.clip((np.arange(30) + 0.5) / 3 - 0.5, 0, 9)
  assert np.allclose(fine[0], want, atol=1e-5)
  near = value.to_fine(coarse, 1.0, (30, 30), 1 / 3, order=0)
  assert near[0, 0] == 0 and near[0, 29] == 9


def test_value_label_rule():
  vcfg = Config(classes={'A': 1.0, 'B': 1.0, 'Dead': 0.0}, combine='max', use='label',
                label_threshold=0.3)
  df = pd.DataFrame({'A': [0.1, 0.5, 0.0], 'B': [0.2, 0.0, 0.29], 'Dead': [0.9, 0.9, 0.9]})
  assert value.frame_value(df, vcfg).tolist() == [0, 1, 0]
  vcfg.combine = 'sum'
  assert value.frame_value(df, vcfg).tolist() == [1, 1, 0]


def test_alignment_recovers_known_shift():
  rng = np.random.default_rng(0)
  g = 0.1
  n = 600
  rgb = np.full((n, n, 3), 190, np.uint8)
  yy, xx = np.mgrid[:n, :n]
  blobs = rng.uniform(80, 520, (60, 2))
  coral = np.zeros((n, n), bool)
  for cy, cx in blobs:
    coral |= (yy - cy) ** 2 + (xx - cx) ** 2 < 12 ** 2
  rgb[coral] = (120, 70, 50)
  acfg = Config(background_grid_m=0.5, background_m=5.0, blur_m=0.7, peak_exclusion_m=1.5,
                min_peak_ratio=1.5, max_shift_m=5.0)
  feat = align.difference_map(rgb, np.ones((n, n), bool), g, acfg)
  # Boat positions are off by (+1.5 m east, -1.0 m north) from the drone image.
  pts = rng.uniform(100, 500, (3000, 2))  # (col, row) in drone pixels
  score = coral[pts[:, 1].astype(int), pts[:, 0].astype(int)].astype(np.float32)
  true_dx, true_dy = 1.5, -1.0
  cols = pts[:, 0] - true_dx / g
  rows = pts[:, 1] + true_dy / g
  dx, dy, r = align.correlate_shifts(feat, cols, rows, score, g, 3.0, 0.25)
  out = align.pick_shift(dx, dy, r, acfg)
  assert out['applied']
  assert abs(out['dx_m'] - true_dx) <= 0.5 and abs(out['dy_m'] - true_dy) <= 0.5


def test_tile_origins_cover_box():
  o = tiles.tile_origins(10.0, -40.0, 90.0, 5.0, 50.0, 25.0)
  for x in np.linspace(10, 89.9, 7):
    for y in np.linspace(-39.9, 5, 7):
      assert any(l <= x < l + 50 and t - 50 < y <= t for l, t in o)
  assert all(l % 25 == 0 and t % 25 == 0 for l, t in o)


def test_best_window():
  rng = np.random.default_rng(0)
  m = 0.1
  mapped = np.zeros((500, 500), bool)
  mapped[100:400, 100:400] = True   # 30 m mapped square
  ok, frac, _ = tiles.best_window(mapped, m, 20.0, 0.8, 200, True, rng)
  assert ok and frac >= 0.8
  ok, frac, _ = tiles.best_window(mapped[:, :200], m, 20.0, 0.8, 200, True, rng)
  assert not ok


def test_filter_frames_rules():
  lcfg = Config(allowed_fix=[1, 2], max_gps_sigma_m=0.1, max_useless_score=0.5)
  df = pd.DataFrame(dict(GPSLatitude=[1, 1, 1, 1, np.nan], GPSLongitude=[1] * 5,
                         GPSfix=[1, 5, 1, 1, 1], GPSsde=[0.01, 0.01, 0.5, 0.01, 0.01],
                         GPSsdn=[0.01] * 5, Useless=[0, 0, 0, 0.9, 0], Blurred=[0] * 5))
  out = boat_labels.filter_frames(df, lcfg)
  assert out['drop'].tolist() == ['', 'gps_fix', 'gps_sigma', 'useless', 'no_gps']


@pytest.mark.skipif(not (CACHE / 'metadata').exists(), reason='no cached METADATA.zip')
def test_read_cached_session():
  path = sorted((CACHE / 'metadata').glob('*TROU-DEAU*.zip'))[0]
  df = boat_labels.read_session(path, path.stem)
  assert {'GPSfix', 'GPSsde', 'Acropore_branched', 'GPSAltitude'} <= set(df.columns)
  assert df.GPSfix.notna().mean() > 0.99


@pytest.mark.skipif(not (CACHE / 'atlas' / 'session_doi.csv').exists(), reason='no index')
def test_index_counts():
  d = pd.read_csv(CACHE / 'atlas' / 'session_doi.csv')
  asv = d[d.session_name.str.contains('_ASV')]
  site = asv.session_name.str.split('_').str[1]
  # 77 St-Leu (the data plan's §10 said 76), 31 Trou d'Eau in index v1.2.6
  assert (site == 'REU-ST-LEU').sum() == 77 and (site == 'REU-TROU-DEAU').sum() == 31


@pytest.mark.skipif(os.environ.get('BOATSIM_NET') != '1', reason='set BOATSIM_NET=1')
def test_remote_zip_member(tmp_path):
  """A member fetched by range request equals the same file in a full download."""
  from boatsim.data.zenodo import Zenodo
  z = Zenodo(Config(api='https://zenodo.org/api/records', user_agent='boatsim-data/0.1',
                    min_interval_s=1.0, retries=3, backoff_s=10.0, timeout_s=120,
                    cache_dir=str(tmp_path / 'cache')))
  local = sorted((CACHE / 'metadata').glob('*TROU-DEAU*.zip'))[0]
  idx = pd.read_csv(CACHE / 'atlas' / 'session_doi.csv')
  doi = idx.set_index('session_name').session_doi[local.stem]
  with zipfile.ZipFile(local) as zl:
    want = zl.read('session_info.csv')
  for v in z.versions(doi):
    f = v['files'].get('METADATA.zip')
    if f and f['size'] == local.stat().st_size:
      info = z.zip_members(f['url'], f['size'])['session_info.csv']
      out = z.fetch_member(f['url'], info, tmp_path / 'session_info.csv', 1)
      assert out.read_bytes() == want
      return
  pytest.fail('no version with the same METADATA.zip as the cached one')
