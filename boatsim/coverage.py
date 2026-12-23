"""What the boat has seen: a fine grid over the survey area.

Grid: coverage.cell_m cells over [0, area_m]^2 in the window frame. A cell is
seen once its centre falls inside the rotated camera footprint, whatever its
size this step (env plan §12.2 D). The value of
each cell is the mean of the window's value layer over the cell, computed once
per episode by sampling the raster ceil(cell_m / res) times per cell and axis
(exactly the pixel mean when cell_m is a whole number of raster pixels; the
raster has the map's own resolution, env plan §12.2 B).

The observation is the grid block-averaged to obs_size_px:
  ch0  fraction of each pixel already seen
  ch1  boat position (square of boat_marker_px) and heading tick
  ch2  fraction of each pixel that is mapped seafloor
"""

import numpy as np


class Coverage:

  def __init__(self, cfg):
    self.cfg = cfg
    d = cfg.derived
    self.cell_m = cfg.coverage.cell_m
    self.n = d.grid_cells
    self.block = d.cells_per_obs_px
    self.obs_n = cfg.coverage.obs_size_px
    self.centres = (np.arange(self.n) + 0.5) * self.cell_m
    self.seen = np.zeros((self.n, self.n), bool)
    self.cell_value = np.zeros((self.n, self.n), np.float32)
    self.total_value = 0.0
    self.found_value = 0.0
    self._mapped_img = np.zeros((self.obs_n, self.obs_n), np.uint8)
    self._seen_img = np.zeros((self.obs_n, self.obs_n), np.uint8)

  def reset(self, window):
    self.cell_value = block_mean(window, window.value, self.n, self.cell_m)
    self.total_value = float(self.cell_value.sum())
    self.found_value = 0.0
    self.seen_count = 0
    self.seen[:] = False
    self._seen_img[:] = 0
    mapped = block_mean(window, window.mapped, self.obs_n,
                        self.cfg.derived.coverage_px_m)
    self._mapped_img = np.round(mapped * 255).astype(np.uint8)

  def footprint_cells(self, x, y, psi, footprint):
    """Boolean mask of cells (over a bounding box) inside the footprint.

    Returns (r0, c0, mask) with mask covering rows r0.. and cols c0..
    """
    half = footprint / 2
    reach = half * (abs(np.cos(psi)) + abs(np.sin(psi)))
    c0 = max(0, int(np.floor((x - reach) / self.cell_m)))
    c1 = min(self.n, int(np.ceil((x + reach) / self.cell_m)) + 1)
    r0 = max(0, int(np.floor((y - reach) / self.cell_m)))
    r1 = min(self.n, int(np.ceil((y + reach) / self.cell_m)) + 1)
    if c0 >= c1 or r0 >= r1:
      return r0, c0, np.zeros((0, 0), bool)
    dx = self.centres[None, c0:c1] - x
    dy = self.centres[r0:r1, None] - y
    c, s = np.cos(psi), np.sin(psi)
    along = dx * c + dy * s
    across = -dx * s + dy * c
    return r0, c0, (np.abs(along) <= half) & (np.abs(across) <= half)

  def update(self, x, y, psi, footprint):
    """Mark the footprint seen. Returns (number of new cells, their value
    summed over cells, i.e. value-weighted cells; times cell_m^2 = m^2)."""
    r0, c0, mask = self.footprint_cells(x, y, psi, footprint)
    if not mask.size:
      return 0, 0.0
    h, w = mask.shape
    seen = self.seen[r0:r0 + h, c0:c0 + w]
    new = mask & ~seen
    value = float(self.cell_value[r0:r0 + h, c0:c0 + w][new].sum())
    seen |= new
    self.found_value += value
    count = int(new.sum())
    self.seen_count += count
    self._refresh_blocks(r0, c0, h, w)
    return count, value

  def _refresh_blocks(self, r0, c0, h, w):
    """Recompute the seen fraction of the obs pixels a footprint touched."""
    b = self.block
    br0, bc0 = r0 // b, c0 // b
    br1, bc1 = -(-(r0 + h) // b), -(-(c0 + w) // b)
    part = self.seen[br0 * b:br1 * b, bc0 * b:bc1 * b]
    frac = part.reshape(br1 - br0, b, bc1 - bc0, b).mean((1, 3))
    self._seen_img[br0:br1, bc0:bc1] = np.round(frac * 255)

  @property
  def seen_frac(self):
    return self.seen_count / self.seen.size

  @property
  def value_frac(self):
    return self.found_value / self.total_value if self.total_value > 0 else 0.0

  def image(self, x, y, psi):
    n = self.obs_n
    img = np.zeros((n, n, 3), np.uint8)
    img[..., 0] = self._seen_img
    img[..., 2] = self._mapped_img
    px_m = self.cfg.derived.coverage_px_m
    col, row = int(np.floor(x / px_m)), int(np.floor(y / px_m))
    m = self.cfg.coverage.boat_marker_px
    lo = -(m // 2)
    img[max(0, row + lo):max(0, row + lo + m),
        max(0, col + lo):max(0, col + lo + m), 1] = 255
    for t in range(1, self.cfg.coverage.heading_tick_px + 1):
      tc = int(np.floor(col + 0.5 + (m / 2 + t - 0.5) * np.cos(psi)))
      tr = int(np.floor(row + 0.5 + (m / 2 + t - 0.5) * np.sin(psi)))
      if 0 <= tr < n and 0 <= tc < n:
        img[tr, tc, 1] = 255
    return img


def block_mean(window, array, n, block_m):
  """Mean of a window raster over n x n blocks of block_m metres (float32).

  Samples k x k points per block on a regular sub-grid, k = ceil(block_m /
  res), so every raster pixel under a block is hit about equally.
  """
  k = max(1, int(np.ceil(block_m / window.res - 1e-6)))
  sub = (np.arange(n * k) + 0.5) * (block_m / k)
  idx = np.clip(np.floor((sub + window.margin_m) / window.res).astype(np.int64),
                0, array.shape[0] - 1)
  samples = array[np.ix_(idx, idx)].astype(np.float32)
  return samples.reshape(n, k, n, k).mean((1, 3))
