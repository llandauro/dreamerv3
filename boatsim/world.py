"""WorldMap: one finished, georeferenced seafloor map, and its files on disk.

A processed map folder holds:
  rgb.png      top-down seafloor image, north up
  mask.png     255 where the map has real seafloor, 0 where nothing was imaged
  value.png    hidden value layer, 0-255 = worth 0.0-1.0 (the agent never sees it)
  meta.yaml    m_per_px plus provenance (dataset, flight, fitted scale, ...)
  preview.jpg  small side-by-side of rgb and value, for checking by eye

Map frame: metres, x to the right (east), y downwards (south), origin at the
top-left pixel corner. Pixel (row, col) covers [col, col+1) x [row, row+1)
times m_per_px.
"""

import dataclasses
import pathlib

import numpy as np
import yaml
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


@dataclasses.dataclass
class WorldMap:
  rgb: np.ndarray        # (H, W, 3) uint8
  mapped: np.ndarray     # (H, W) bool
  value: np.ndarray      # (H, W) float32 in [0, 1]
  m_per_px: float
  meta: dict = dataclasses.field(default_factory=dict)

  @classmethod
  def from_arrays(cls, rgb, m_per_px, mapped=None, value=None, meta=None):
    """Build a map from arrays, checking shapes and types.

    rgb: (H, W, 3) uint8. m_per_px: metres per pixel (> 0).
    mapped: (H, W) bool-like, None = everything mapped.
    value: (H, W) floats in [0, 1], None = no value layer (the map source's
    caller fills it per maps.missing_value).
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
      raise ValueError(f'rgb must be (H, W, 3), got {rgb.shape}')
    if rgb.dtype != np.uint8:
      raise ValueError(f'rgb must be uint8, got {rgb.dtype}')
    shape = rgb.shape[:2]
    mapped = (np.ones(shape, bool) if mapped is None
              else np.asarray(mapped).astype(bool))
    if mapped.shape != shape:
      raise ValueError(f'mapped {mapped.shape} does not match rgb {shape}')
    if value is not None:
      value = np.asarray(value, np.float32)
      if value.shape != shape:
        raise ValueError(f'value {value.shape} does not match rgb {shape}')
      if value.size and (value.min() < 0 or value.max() > 1):
        raise ValueError('value must lie in [0, 1]')
    if not m_per_px or m_per_px <= 0:
      raise ValueError(f'm_per_px must be positive, got {m_per_px}')
    return cls(rgb, mapped, value, float(m_per_px), dict(meta or {}))

  @property
  def size_m(self):
    h, w = self.mapped.shape
    return w * self.m_per_px, h * self.m_per_px

  def save(self, folder, output_cfg):
    """output_cfg: the 'output' block of data.yaml."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(self.rgb).save(folder / 'rgb.png')
    Image.fromarray(self.mapped.astype(np.uint8) * 255).save(folder / 'mask.png')
    value8 = np.round(np.clip(self.value, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(value8).save(folder / 'value.png')
    meta = dict(self.meta, m_per_px=float(self.m_per_px),
                height_px=int(self.mapped.shape[0]),
                width_px=int(self.mapped.shape[1]),
                mapped_frac=float(self.mapped.mean()),
                value_mean_over_mapped=float(
                    self.value[self.mapped].mean() if self.mapped.any() else 0))
    with open(folder / 'meta.yaml', 'w') as f:
      yaml.safe_dump(_plain(meta), f, sort_keys=False)
    self.preview(output_cfg.preview_px, output_cfg.preview_value_opacity,
                 output_cfg.preview_unmapped_grey).save(
        folder / 'preview.jpg', quality=output_cfg.preview_jpeg_quality)

  def preview(self, max_px, value_opacity, unmapped_grey):
    scale = max_px / max(self.rgb.shape[:2])
    size = (max(1, int(self.rgb.shape[1] * scale)),
            max(1, int(self.rgb.shape[0] * scale)))
    rgb = np.array(Image.fromarray(self.rgb).resize(size, Image.BILINEAR))
    val = np.array(Image.fromarray(
        (self.value * 255).astype(np.uint8)).resize(size, Image.BILINEAR))
    mapped = np.array(Image.fromarray(
        self.mapped.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    # Value overlay: valuable spots tinted red, unmapped area dark.
    over = rgb.astype(np.float32)
    over = over * (1 - value_opacity) + value_opacity * np.stack(
        [val, np.zeros_like(val), np.zeros_like(val)], -1)
    over[~mapped] = unmapped_grey
    return Image.fromarray(
        np.concatenate([rgb, over.astype(np.uint8)], axis=1))

  @classmethod
  def load(cls, folder, value_file='value.png'):
    folder = pathlib.Path(folder)
    with open(folder / 'meta.yaml') as f:
      meta = yaml.safe_load(f)
    rgb = np.array(Image.open(folder / 'rgb.png').convert('RGB'))
    mask_path = folder / 'mask.png'
    if mask_path.exists():
      mapped = np.array(Image.open(mask_path).convert('L')) > 127
    else:
      mapped = np.ones(rgb.shape[:2], bool)
    value_path = folder / value_file
    if value_path.exists():
      value = np.array(Image.open(value_path).convert('L')).astype(
          np.float32) / 255
    else:
      value = None
    return cls(rgb, mapped, value, float(meta['m_per_px']), meta)


def _plain(obj):
  """Make numpy scalars and tuples YAML-safe."""
  if isinstance(obj, dict):
    return {str(k): _plain(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)):
    return [_plain(v) for v in obj]
  if isinstance(obj, np.generic):
    return obj.item()
  return obj
