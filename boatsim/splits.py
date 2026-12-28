"""Experiment splits: which processed maps train and which evaluate (env plan §12.2 L).

Read from the file named by env.yaml maps.folder.splits_file (configs/splits.yaml):

  active: reunion_baseline
  check_overlap: true
  experiments:
    reunion_baseline:
      train: [REU-ST-LEU, REU-ST-LEU-PORT]
      eval: {trou_deau: [REU-TROU-DEAU], hermitage: [REU-HERMITAGE]}

Patterns are folder globs under maps.folder.root; one without a '/' is a site
code and means '<code>/*'. maps.folder.experiment picks the experiment (null =
the file's active one). Splits the simulator accepts:

  train          the experiment's train maps
  eval           every eval set together (each map still tagged with its set)
  eval/<set>     one eval set, e.g. eval/trou_deau

With splits_file: null, maps.folder.splits (inline train / eval lists) is used
as before, with no eval sets.
"""

import functools
import pathlib

import yaml

from boatsim.config import resolve_path
from boatsim.world import image_file


def uses_splits_file(cfg):
  return (cfg.maps.source == 'folder' and
          bool(cfg.maps.folder.get('splits_file')))


def _read(path):
  return _read_cached(str(path), pathlib.Path(path).stat().st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _read_cached(path, mtime_ns):  # re-read when the file changes
  del mtime_ns
  with open(path) as f:
    return yaml.safe_load(f)


def experiment(cfg):
  """The chosen experiment: dict(name, train, eval, check_overlap), or None."""
  if not uses_splits_file(cfg):
    return None
  path = resolve_path(cfg.maps.folder.splits_file)
  data = _read(str(path))
  name = cfg.maps.folder.get('experiment') or data.get('active')
  experiments = data.get('experiments') or {}
  if name not in experiments:
    raise ValueError(f'experiment {name!r} is not in {path} '
                     f'(experiments: {sorted(experiments)})')
  exp = experiments[name]
  evals = exp.get('eval') or {}
  if not isinstance(evals, dict):
    raise ValueError(f'{path}: experiments.{name}.eval must map set names '
                     'to pattern lists')
  for set_name in evals:
    if '/' in str(set_name):
      raise ValueError(f'{path}: eval set name {set_name!r} may not hold "/"')
  return dict(name=name, train=list(exp.get('train') or []),
              eval={str(k): list(v or []) for k, v in evals.items()},
              check_overlap=bool(data.get('check_overlap', True)),
              file=str(path))


def eval_set_names(cfg):
  exp = experiment(cfg)
  return list(exp['eval']) if exp else []


def ready_eval_sets(cfg):
  """Eval sets that have at least one map on disk, in file order.

  A set whose site is not processed yet (no maps) is left out with a warning,
  so runs can start before every eval site exists; it joins once its maps do.
  """
  exp = experiment(cfg)
  if not exp:
    return []
  root = resolve_path(cfg.maps.folder.root)
  ready = [s for s, pats in exp['eval'].items() if resolve(root, pats)]
  missing = [s for s in exp['eval'] if s not in ready]
  if missing:
    import warnings
    warnings.warn(f'experiment {exp["name"]!r}: eval sets {missing} have no '
                  f'maps under {root} yet and are skipped')
  return ready


def split_patterns(exp, split):
  if split == 'train':
    return exp['train']
  if split == 'eval':
    return [p for pats in exp['eval'].values() for p in pats]
  if split.startswith('eval/'):
    set_name = split[len('eval/'):]
    if set_name not in exp['eval']:
      raise ValueError(f'experiment {exp["name"]!r} has no eval set '
                       f'{set_name!r} (sets: {sorted(exp["eval"])})')
    return exp['eval'][set_name]
  raise ValueError(f"split must be 'train', 'eval' or 'eval/<set>', got {split!r}")


def expand(pattern):
  """A bare site code means every map of that site."""
  pattern = str(pattern).strip('/')
  return pattern if '/' in pattern else f'{pattern}/*'


def resolve(root, patterns):
  """Map folder names (relative to root) matching the patterns, in order."""
  root = pathlib.Path(root)
  names = []
  for pattern in patterns:
    for path in sorted(root.glob(expand(pattern))):
      if image_file(path) is not None and (path / 'meta.yaml').exists():
        name = str(path.relative_to(root))
        if name not in names:
          names.append(name)
  return names


def resolved(cfg):
  """{'train': [...], 'eval/<set>': [...], ...} for the chosen experiment."""
  exp = experiment(cfg)
  root = resolve_path(cfg.maps.folder.root)
  out = {'train': resolve(root, exp['train'])}
  for set_name, pats in exp['eval'].items():
    out[f'eval/{set_name}'] = resolve(root, pats)
  return out


def set_of_maps(cfg):
  """{map name: eval set name} over every eval set of the experiment."""
  out = {}
  for split, names in resolved(cfg).items():
    if split.startswith('eval/'):
      for name in names:
        out.setdefault(name, split[len('eval/'):])
  return out


def _outline(root, name):
  """(crs, left, bottom, right, top) in map metres from meta.yaml, or None."""
  with open(pathlib.Path(root) / name / 'meta.yaml') as f:
    meta = yaml.safe_load(f) or {}
  if 'crs' not in meta or 'top_left_m' not in meta:
    return None
  left, top = (float(v) for v in meta['top_left_m'])
  if 'size_m' in meta:
    w, h = (float(v) for v in meta['size_m'])
  else:
    w = meta['width_px'] * meta['m_per_px']
    h = meta['height_px'] * meta['m_per_px']
  return str(meta['crs']), left, top - h, left + w, top


def overlaps(cfg):
  """Train/eval map pairs that share ground: [(train, eval, m^2), ...].

  Uses the CRS and top-left corner the pipeline writes to meta.yaml (data
  plan §6, north-up maps). Maps in different CRSs never overlap; maps
  without them are skipped.
  """
  root = resolve_path(cfg.maps.folder.root)
  maps = resolved(cfg)
  train = [(n, _outline(root, n)) for n in maps['train']]
  pairs = []
  for split, names in maps.items():
    if split == 'train':
      continue
    for e in names:
      eo = _outline(root, e)
      if eo is None:
        continue
      for t, to in train:
        if to is None or to[0] != eo[0]:
          continue
        dx = min(to[3], eo[3]) - max(to[1], eo[1])
        dy = min(to[4], eo[4]) - max(to[2], eo[2])
        if dx > 0 and dy > 0:
          pairs.append((t, e, dx * dy))
  return pairs


def check(cfg):
  """Refuse train/eval maps that share ground (check_overlap in the file)."""
  exp = experiment(cfg)
  if not exp or not exp['check_overlap']:
    return
  pairs = overlaps(cfg)
  if pairs:
    shown = '; '.join(f'{t} / {e} ({a:.0f} m^2)' for t, e, a in pairs[:5])
    raise ValueError(
        f'experiment {exp["name"]!r}: {len(pairs)} train/eval map pairs '
        f'overlap on the ground, e.g. {shown}. Change {exp["file"]} or set '
        'check_overlap: false')


def summary(cfg):
  """What a run records in its logdir: experiment name and resolved maps."""
  exp = experiment(cfg)
  if not exp:
    return None
  return dict(experiment=exp['name'], file=exp['file'],
              patterns=dict(train=exp['train'], eval=exp['eval']),
              maps=resolved(cfg))
