"""Build simulator map folders from real survey data (data plan §8).

  python -m boatsim.data.prepare                          # every eligible flight (data.yaml)
  python -m boatsim.data.prepare --sites REU-TROU-DEAU    # one drone site
  python -m boatsim.data.prepare --flights 20231204_REU-TROU-DEAU_UAV-01_01
  python -m boatsim.data.prepare --index-only             # S1 only: writes eligible.csv
  python -m boatsim.data.prepare --only-value             # redo S7-S9 from cached frame tables
  python -m boatsim.data.prepare --clean-raw              # delete each orthophoto once its tiles are built
  python -m boatsim.data.prepare --data-config my_data.yaml --env-config my_env.yaml

Every setting comes from data.yaml; from env.yaml only the survey-window keys (world.area_m,
world.min_mapped_frac, world.hard_boundary_m, world.random_rotation) and the camera footprint,
which size and check the tiles (S8). Reruns resume: nothing is fetched twice.
"""

import argparse
import datetime
import json
import pathlib
import sys
import time
import warnings

import pandas as pd
import yaml

from boatsim.config import load_config, plain
from boatsim.data.registry import builder


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--dataset', default='seatizen')
  p.add_argument('--data-config', default=None, help='default: boatsim/configs/data.yaml')
  p.add_argument('--env-config', default=None, help='default: boatsim/configs/env.yaml')
  p.add_argument('--sites', nargs='*', help='drone site codes (overrides process.sites)')
  p.add_argument('--flights', nargs='*', help='only these drone flights')
  p.add_argument('--index-only', action='store_true', help='stop after S1')
  p.add_argument('--only-value', action='store_true',
                 help='recompute S7-S9 without fetching (uses cached frames, and the '
                      'orthophoto if still in raw_dir, else the saved tiles)')
  p.add_argument('--clean-raw', action='store_true',
                 help="delete each flight's orthophoto from raw_dir after its tiles are built")
  args = p.parse_args(argv)

  with warnings.catch_warnings():
    warnings.simplefilter('ignore')  # env.yaml battery warning: not relevant to map building
    cfg = load_config(args.env_config, args.data_config or True)

  def log(msg):
    print(f'[{datetime.datetime.now():%H:%M:%S}] {msg}', flush=True)

  b = builder(args.dataset)(cfg, log)
  flights = b.index(args.sites, args.flights)
  todo = [f for f in flights if f['eligible']]
  log(f'S1: {len(todo)} of {len(flights)} drone flights eligible; '
      f'{sum(f["ortho_gb"] for f in todo):.1f} GB of orthophotos')
  if args.index_only:
    return 0

  report_path = b.out_root / 'report.csv'
  rows = (pd.read_csv(report_path).to_dict('records') if report_path.exists() else [])
  failed = []
  for k, fl in enumerate(todo):
    log(f'=== flight {k + 1}/{len(todo)}: {fl["flight"]}')
    t0 = time.time()
    try:
      rep = b.build_flight(fl, only_value=args.only_value)
    except Exception as e:  # noqa: BLE001 (one bad flight must not stop the others)
      log(f'FAILED {fl["flight"]}: {type(e).__name__}: {e}')
      failed.append(fl['flight'])
      continue
    rep['ortho_version'] = fl.get('ortho_version')
    rep['minutes'] = round((time.time() - t0) / 60, 1)
    (b.work / 'flights' / fl['flight'] / 'report.yaml').write_text(
        yaml.safe_dump(plain(_jsonable(rep)), sort_keys=False))
    row = dict(flight=fl['flight'], site=fl['site'], date=fl['date'], crs=fl['crs'],
               sessions=len(rep.get('sessions', {})), frames_inside=rep.get('frames_inside'),
               coral_share_frames=round(rep.get('coral_share_frames', 0), 3),
               native_cm_px=round(100 * rep.get('native_m_per_px', 0), 2),
               align_applied=rep.get('align', {}).get('applied'),
               align_dx_m=rep.get('align', {}).get('best_dx_m'),
               align_dy_m=rep.get('align', {}).get('best_dy_m'),
               align_r_best=_r(rep.get('align', {}).get('r_best')),
               align_r_zero=_r(rep.get('align', {}).get('r_zero')),
               align_peak_ratio=_r(rep.get('align', {}).get('peak_ratio')),
               tiles_kept=rep.get('tiles_kept', 0), tiles_dropped=rep.get('tiles_dropped', 0),
               flags=' '.join(rep['flags']), built=datetime.date.today().isoformat())
    rows = [r for r in rows if r['flight'] != fl['flight']] + [row]
    pd.DataFrame(rows).sort_values('flight').to_csv(report_path, index=False)
    if args.clean_raw:
      tif = b.ortho_path(fl['flight'])
      if tif.exists():
        tif.unlink()
        log(f'  deleted {tif}')
  log(f'done: {len(todo) - len(failed)} flights built, {len(failed)} failed {failed}; '
      f'report {report_path}')
  return 1 if failed else 0


def _r(x):
  return None if x is None else round(float(x), 3)


def _jsonable(x):
  return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


if __name__ == '__main__':
  sys.exit(main())
