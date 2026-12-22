"""What the boat has seen: a fine grid over the survey area.

Grid: coverage.cell_m cells over [0, area_m]^2 in the window frame. A cell is
seen once its centre falls inside the rotated camera footprint. The value of
each cell is the mean of the window's value layer over the cell, computed once
per episode.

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
    self.half = cfg.camera.footprint_m / 2
    self.centres = (np.arange(self.n) + 0.5) * self.cell_m
    self.seen = np.zeros((self.n, self.n), bool)
    self.cell_value = np.zeros((self.n, self.n), np.float32)
    self.total_value = 0.0
    self.found_value = 0.0
    self._mapped_img = np.zeros((self.obs_n, self.obs_n), np.uint8)
    self._seen_img = np.zeros((self.obs_n, self.obs_n), np.uint8)

  def reset(self, window):
    k = self.cfg.derived.map_px_per_cell
    inner = window.inner(window.value)
    self.cell_value = inner.reshape(self.n, k, self.n, k).mean((1, 3))
    self.total_value = float(self.cell_value.sum())
    self.found_value = 0.0
    self.seen_count = 0
    self.seen[:] = False
    self._seen_img[:] = 0
    mapped = window.inner(window.mapped).astype(np.float32)
    b = mapped.shape[0] // self.obs_n
    self._mapped_img = np.round(
        mapped.reshape(self.obs_n, b, self.obs_n, b).mean((1, 3)) * 255
    ).astype(np.uint8)

  def footprint_cells(self, x, y, psi):
    """Boolean mask of cells (over a bounding box) inside the footprint.

    Returns (r0, c0, mask) with mask covering rows r0.. and cols c0..
    """
    reach = self.half * (abs(np.cos(psi)) + abs(np.sin(psi)))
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
    return r0, c0, (np.abs(along) <= self.half) & (np.abs(across) <= self.half)

  def update(self, x, y, psi):
    """Mark the footprint seen. Returns (number of new cells, their value)."""
    r0, c0, mask = self.footprint_cells(x, y, psi)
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
