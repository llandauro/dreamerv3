"""Folder source: processed map folders on disk (data plan §5 format).

  <root>/<name>/rgb.png     required
  <root>/<name>/meta.yaml   required, with m_per_px
  <root>/<name>/mask.png    optional (missing = everything mapped)
  <root>/<name>/<value_file> optional (missing = maps.missing_value)

Any data pipeline that writes this layout works; nothing here is specific to
one dataset. Splits list folder names or glob patterns relative to root.
"""

from boatsim.config import resolve_path
from boatsim.sources import MapSource, register
from boatsim.world import WorldMap


@register('folder')
class FolderSource(MapSource):

  def __init__(self, options, split, m_per_px, cfg):
    super().__init__(options, split, m_per_px, cfg)
    self.root = resolve_path(options.root)
    if split not in options.splits:
      raise ValueError(f'maps.folder.splits has no {split!r} list')

  def names(self):
    names = []
    for pattern in self.options.splits[self.split] or []:
      for path in sorted(self.root.glob(pattern)):
        if (path / 'rgb.png').exists() and (path / 'meta.yaml').exists():
          name = str(path.relative_to(self.root))
          if name not in names:
            names.append(name)
    return names

  def load_map(self, name):
    world = WorldMap.load(self.root / name, self.options.value_file)
    return WorldMap.from_arrays(world.rgb, world.m_per_px, world.mapped,
                                world.value, world.meta)
