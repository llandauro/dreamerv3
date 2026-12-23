"""Folder source: processed map folders on disk (data plan §6 format).

  <root>/<name>/rgb.jpg or rgb.png  required (png wins if both exist)
  <root>/<name>/meta.yaml           required, with m_per_px
  <root>/<name>/mask.png            optional (missing = everything mapped)
  <root>/<name>/<value_file>        optional (missing = maps.missing_value)
  <root>/<name>/depth.png           optional, 16-bit mm, 0 = unknown
                                    (missing = camera.footprint_m everywhere)

Any data pipeline that writes this layout works; nothing here is specific to
one dataset. Which folders train and evaluate comes from the experiment in
maps.folder.splits_file (boatsim/splits.py, env plan §12.2 L), or, with
splits_file: null, from the inline maps.folder.splits lists (glob patterns
relative to root).
"""

from boatsim import splits
from boatsim.config import resolve_path
from boatsim.sources import MapSource, register
from boatsim.world import WorldMap, image_file


@register('folder')
class FolderSource(MapSource):

  def __init__(self, options, split, m_per_px, cfg):
    super().__init__(options, split, m_per_px, cfg)
    self.root = resolve_path(options.root)
    self.experiment = splits.experiment(cfg)
    if self.experiment:
      self.patterns = splits.split_patterns(self.experiment, split)
      splits.check(cfg)
    else:
      if split not in options.splits:
        raise ValueError(f'maps.folder.splits has no {split!r} list')
      # Inline lists are used as globs exactly as written (no site shorthand).
      self.patterns = list(options.splits[split] or [])

  def names(self):
    if self.experiment:
      return splits.resolve(self.root, self.patterns)
    names = []
    for pattern in self.patterns:
      for path in sorted(self.root.glob(pattern)):
        if image_file(path) is not None and (path / 'meta.yaml').exists():
          name = str(path.relative_to(self.root))
          if name not in names:
            names.append(name)
    return names

  def load_map(self, name):
    world = WorldMap.load(self.root / name, self.options.value_file)
    return WorldMap.from_arrays(world.rgb, world.m_per_px, world.mapped,
                                world.value, world.meta, world.depth)
