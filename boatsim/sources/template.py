"""Template for a new dataset's map source. Copy this file, then fill in the
four functions marked TODO. Nothing else in the simulator needs to change.

Use it with, in env.yaml:

  maps:
    source: boatsim.sources.my_dataset:MyDatasetSource
    custom:                 # anything your source needs; arrives as self.options
      root: ~/data/my_dataset
      train: [site_a, site_b]
      eval: [site_c]

What the simulator needs from each map, and nothing more:

  rgb       (H, W, 3) uint8   top-down seafloor image, north up (row 0 = north)
  m_per_px  float             metres per pixel, any value: with
                              maps.resolution_mismatch: keep (default) the
                              camera resamples the map (env plan §12.2 B)
  mapped    (H, W) bool       True where there is real seafloor. None = all
  value     (H, W) float 0-1  how much each pixel counts as "coral" for the
                              reward. None = maps.missing_value decides
                              (uniform: every mapped pixel is worth 1)
  depth     (H, W) float m    optional water depth, NaN = unknown; pass it as
                              WorldMap.from_arrays(..., depth=...)

Maps should be at least world.area_m across (20 m by default) with at least
world.min_mapped_frac of a window mapped, or no survey window will fit.
"""

from boatsim.sources import MapSource
from boatsim.world import WorldMap


class TemplateSource(MapSource):

  def names(self):
    # TODO: return the map names for self.split ('train' or 'eval'), e.g.
    #   return list(self.options[self.split])
    raise NotImplementedError('list the maps of self.split')

  def load_map(self, name):
    rgb = self._rgb(name)
    return WorldMap.from_arrays(
        rgb=rgb,
        m_per_px=self._m_per_px(name),
        mapped=self._mapped(name),
        value=self._value(name),
        meta={'source': 'template', 'name': name})

  def _rgb(self, name):
    # TODO: (H, W, 3) uint8 image of the map, north up.
    raise NotImplementedError

  def _m_per_px(self, name):
    # TODO: metres per pixel of that image.
    raise NotImplementedError

  def _mapped(self, name):
    # TODO (optional): (H, W) bool, True where seafloor was imaged.
    return None

  def _value(self, name):
    # TODO (optional): (H, W) floats in [0, 1], the "coral" value per pixel.
    return None
