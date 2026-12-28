"""S4 orthophoto fetch helpers and S5 reading it on the map grid (data plan §5).

Map grid: north up, square pixels of m_per_px, given by its top-left corner (left, top) in the
map's CRS and its size in pixels. Pixel (row, col) covers
[left + col*m, left + (col+1)*m) x (top - (row+1)*m, top - row*m].
This is the frame boatsim/world.py uses (x east, y south, origin at the top-left corner).
"""

import dataclasses
import math

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds


@dataclasses.dataclass
class Grid:
  crs: str
  left: float
  top: float
  m_per_px: float
  height: int
  width: int

  @property
  def transform(self):
    return from_origin(self.left, self.top, self.m_per_px, self.m_per_px)

  @property
  def right(self):
    return self.left + self.width * self.m_per_px

  @property
  def bottom(self):
    return self.top - self.height * self.m_per_px

  def to_px(self, east, north):
    """CRS coordinates -> fractional (col, row); pixel centres sit at .5."""
    return ((np.asarray(east) - self.left) / self.m_per_px,
            (self.top - np.asarray(north)) / self.m_per_px)

  def coarse(self, m_per_px):
    """A grid over the same area with another pixel size (covers at least this grid)."""
    return Grid(self.crs, self.left, self.top, m_per_px,
                int(math.ceil(self.height * self.m_per_px / m_per_px - 1e-9)),
                int(math.ceil(self.width * self.m_per_px / m_per_px - 1e-9)))


def resampling(name):
  return getattr(Resampling, name)


def read_header(path):
  """CRS, size, resolution, bounds and overview factors of a GeoTIFF."""
  with rasterio.open(path) as ds:
    return dict(crs=str(ds.crs), width=ds.width, height=ds.height, count=ds.count,
                res=[float(r) for r in ds.res], bounds=[float(b) for b in ds.bounds],
                overviews=ds.overviews(1), dtype=ds.dtypes[0],
                rotated=bool(ds.transform.b or ds.transform.d))


def read_outline(path):
  """Alpha band of the smallest overview that reads completely from a partial file.

  The orthophotos are cloud-optimised GeoTIFFs whose overviews come first in the file, so the
  first few MB of the file hold the smallest ones (check C5). Returns (alpha > 0, transform),
  or (None, None) if no overview is complete yet.
  """
  with rasterio.open(path) as ds:
    levels = list(range(len(ds.overviews(1))))
  for level in reversed(levels):
    try:
      with rasterio.open(path, overview_level=level) as ov:
        alpha = ov.read(ov.count)
        return alpha > 0, ov.transform
    except Exception:  # noqa: BLE001 (truncated file: try the next larger overview)
      continue
  return None, None


def target_crs(proj_cfg, ortho_crs):
  return ortho_crs if str(proj_cfg.crs) == 'auto' else CRS.from_user_input(
      proj_cfg.crs).to_string()


def read_on_grid(path, grid, method='average'):
  """Orthophoto resampled onto grid -> rgb (H, W, 3) uint8 and imaged (H, W) bool.

  Pixels outside the orthophoto get rgb 0 and imaged False. GDAL picks an overview when the
  grid is much coarser than the file (used by S6 at 10 cm/px).
  """
  rgb = np.zeros((grid.height, grid.width, 3), np.uint8)
  alpha = np.zeros((grid.height, grid.width), np.uint8)
  with rasterio.open(path) as ds:
    if CRS.from_user_input(grid.crs) != ds.crs or ds.transform.b or ds.transform.d:
      with WarpedVRT(ds, crs=grid.crs, transform=grid.transform, width=grid.width,
                     height=grid.height, resampling=resampling(method)) as vrt:
        data = vrt.read()
      rgb[:] = np.moveaxis(data[:3], 0, -1)
      alpha[:] = data[3] if data.shape[0] > 3 else 255
      return rgb, alpha > 127
    # Same CRS, north up: a windowed read of the overlap.
    b = ds.bounds
    m = grid.m_per_px
    c0 = max(0, math.ceil((b.left - grid.left) / m - 1e-6))
    c1 = min(grid.width, math.floor((b.right - grid.left) / m + 1e-6))
    r0 = max(0, math.ceil((grid.top - b.top) / m - 1e-6))
    r1 = min(grid.height, math.floor((grid.top - b.bottom) / m + 1e-6))
    if c1 <= c0 or r1 <= r0:
      return rgb, alpha > 0
    window = from_bounds(grid.left + c0 * m, grid.top - r1 * m,
                         grid.left + c1 * m, grid.top - r0 * m, ds.transform)
    data = ds.read(window=window, out_shape=(ds.count, r1 - r0, c1 - c0),
                   resampling=resampling(method))
  rgb[r0:r1, c0:c1] = np.moveaxis(data[:3], 0, -1)
  alpha[r0:r1, c0:c1] = data[3] if data.shape[0] > 3 else 255
  return rgb, alpha > 127
