"""WorldMap: one finished, georeferenced seafloor map, and its files on disk.

A processed map folder holds:
  rgb.jpg      top-down seafloor image, north up (or rgb.png; data.yaml
               output.rgb_format picks which one save() writes)
  mask.png     255 where the map has real seafloor, 0 where nothing was imaged
  value.png    hidden value layer, 0-255 = worth 0.0-1.0 (the agent never sees it)
  depth.png    optional, 16-bit water depth in mm, 0 = unknown (env plan §12.2 C)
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
  depth: np.ndarray = None  # (H, W) float32 metres, NaN = unknown; None = no layer

  @classmethod
  def from_arrays(cls, rgb, m_per_px, mapped=None, value=None, meta=None,
                  depth=None):
    """Build a map from arrays, checking shapes and types.

    rgb: (H, W, 3) uint8. m_per_px: metres per pixel (> 0).
    mapped: (H, W) bool-like, None = everything mapped.
    value: (H, W) floats in [0, 1], None = no value layer (the map source's
    caller fills it per maps.missing_value).
    depth: (H, W) water depth in metres, NaN (or <= 0) = unknown, None = no
    depth layer (the camera then uses camera.footprint_m).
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
    if depth is not None:
      depth = np.array(depth, np.float32)
      if depth.shape != shape:
        raise ValueError(f'depth {depth.shape} does not match rgb {shape}')
      depth[~(depth > 0)] = np.nan   # also turns NaN and <= 0 into unknown
    if not m_per_px or m_per_px <= 0:
      raise ValueError(f'm_per_px must be positive, got {m_per_px}')
    return cls(rgb, mapped, value, float(m_per_px), dict(meta or {}), depth)

  @property
  def size_m(self):
    h, w = self.mapped.shape
    return w * self.m_per_px, h * self.m_per_px

  def save(self, folder, output_cfg):
    """output_cfg: the 'output' block of data.yaml.

    output_cfg.rgb_format (jpg | png, default png) picks the image file; the
    other one is removed so a folder never holds two images.
    """
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fmt = output_cfg.get('rgb_format', 'png')
    if fmt not in RGB_FILES:
      raise ValueError(f"output.rgb_format must be 'jpg' or 'png', got {fmt!r}")
    if fmt == 'jpg':
      Image.fromarray(self.rgb).save(
          folder / 'rgb.jpg', quality=output_cfg.get('rgb_jpeg_quality', 90))
    else:
      Image.fromarray(self.rgb).save(folder / 'rgb.png')
    for other, name in RGB_FILES.items():
      if other != fmt and (folder / name).exists():
        (folder / name).unlink()
    Image.fromarray(self.mapped.astype(np.uint8) * 255).save(folder / 'mask.png')
    value8 = np.round(np.clip(self.value, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(value8).save(folder / 'value.png')
    depth_meta = {}
    if self.depth is not None:
      known = np.isfinite(self.depth) & (self.depth > 0)
      mm = np.zeros(self.depth.shape, np.uint16)
      mm[known] = np.clip(np.round(self.depth[known] * 1000), 1, 65535)
      Image.fromarray(mm).save(folder / 'depth.png')
      depth_meta = {'depth_known_frac': float(known.mean()),
                    'depth_median_m': (float(np.median(self.depth[known]))
                                       if known.any() else None)}
    elif (folder / 'depth.png').exists():
      (folder / 'depth.png').unlink()
    meta = dict(self.meta, **depth_meta, m_per_px=float(self.m_per_px),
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
    rgb_path = image_file(folder)
    if rgb_path is None:
      raise FileNotFoundError(f'{folder} has no rgb.png or rgb.jpg')
    rgb = np.array(Image.open(rgb_path).convert('RGB'))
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
    depth = None
    depth_path = folder / 'depth.png'
    if depth_path.exists():
      mm = np.array(Image.open(depth_path)).astype(np.float32)
      depth = np.where(mm > 0, mm / 1000, np.nan).astype(np.float32)
    return cls(rgb, mapped, value, float(meta['m_per_px']), meta, depth)


RGB_FILES = {'png': 'rgb.png', 'jpg': 'rgb.jpg'}


def image_file(folder):
  """The map image of a folder: rgb.png, else rgb.jpg, else None."""
  for name in RGB_FILES.values():
    if (pathlib.Path(folder) / name).exists():
      return pathlib.Path(folder) / name
  return None


def _plain(obj):
  """Make numpy scalars and tuples YAML-safe."""
  if isinstance(obj, dict):
    return {str(k): _plain(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)):
    return [_plain(v) for v in obj]
  if isinstance(obj, np.generic):
    return obj.item()
  return obj
