"""Down-looking camera: a rotated square crop of the window raster.

Image-up = boat-forward, image-right = boat's starboard side. The footprint
side follows the water depth under the boat each step (camera.footprint_mode:
depth, env plan §12.2 A):

  footprint = footprint_per_height * (depth + height_offset_m),
              clipped to footprint_range_m

Where the depth is unknown, the previous step's footprint is kept; at reset it
starts from the median depth of the window, or camera.footprint_m when the map
has no depth. footprint_mode: fixed always uses camera.footprint_m.

The crop samples the window raster every footprint / size_px metres, using the
true pose (env plan §12.2 B). Where the map is finer than that, it reads the
2x pyramid level whose pixels are closest to (not above) the sample spacing,
so each image pixel averages the seafloor under it; where the map is coarser,
pixels repeat (upsampled, blurrier than a real camera) and
last_upsampled is set.
degrade() adds realism effects; all are off until tuned against boat footage
(env.yaml -> camera.degrade).
"""

import numpy as np
from scipy import ndimage


class Camera:

  def __init__(self, cfg):
    self.cfg = cfg
    self.c = cfg.camera
    n = self.c.size_px
    # Pixel centres for a footprint of 1 m; scaled by the footprint per step.
    centres = (np.arange(n) + 0.5 - n / 2) / n
    # Body-frame offsets of each image pixel: forward (up) and right.
    self.fwd = -centres[:, None] * np.ones((1, n))   # row 0 = furthest forward
    self.right = np.ones((n, 1)) * centres[None, :]
    self.outside = np.asarray(cfg.world.outside_rgb, np.uint8)
    self.depth_mode = self.c.footprint_mode == 'depth'
    self.footprint = float(self.c.footprint_m)
    self.last_upsampled = False

  # ------------------------------------------------------------ footprint

  def footprint_for_depth(self, depth):
    c = self.c
    lo, hi = c.footprint_range_m
    return float(np.clip(c.footprint_per_height * (depth + c.height_offset_m),
                         lo, hi))

  def reset(self, window):
    """Start footprint: median depth of the survey area, else footprint_m."""
    self.footprint = float(self.c.footprint_m)
    if self.depth_mode and window.depth is not None:
      inner = window.inner(window.depth)
      step = max(1, inner.shape[0] // 256)
      known = inner[::step, ::step]
      known = known[np.isfinite(known)]
      if known.size:
        self.footprint = self.footprint_for_depth(float(np.median(known)))
    return self.footprint

  def follow_depth(self, window, x, y):
    """Footprint for the boat at (x, y); unknown depth keeps the last one."""
    if self.depth_mode and window.depth is not None:
      col, row = window.to_px([x, y])
      n = window.depth.shape[0]
      if 0 <= row < n and 0 <= col < n:
        d = window.depth[row, col]
        if np.isfinite(d):
          self.footprint = self.footprint_for_depth(float(d))
    return self.footprint

  # ------------------------------------------------------------ image

  def footprint_points(self, x, y, psi, footprint=None):
    """Window-frame coordinates (n, n, 2) of every image pixel centre."""
    f = self.footprint if footprint is None else footprint
    c, s = np.cos(psi), np.sin(psi)
    # forward = (c, s), right = (-s, c) in the y-down frame.
    px = x + f * (self.fwd * c - self.right * s)
    py = y + f * (self.fwd * s + self.right * c)
    return np.stack([px, py], -1)

  def observe(self, window, x, y, psi, rng=None):
    """Image at the current footprint (set by reset / follow_depth)."""
    pts = self.footprint_points(x, y, psi)
    ratio = self.footprint / self.c.size_px / window.res
    level = (min(len(window.levels) - 1, int(np.floor(np.log2(ratio) + 1e-6)))
             if ratio > 1 else 0)
    self.last_upsampled = ratio < 1 - 1e-6
    raster = window.levels[level]
    lres = window.res * 2 ** level
    idx = np.floor((pts + window.margin_m) / lres).astype(np.int64)
    h, w = raster.shape[:2]
    cols, rows = idx[..., 0], idx[..., 1]
    valid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    cols = np.clip(cols, 0, w - 1)
    rows = np.clip(rows, 0, h - 1)
    image = raster[rows, cols]
    image[~valid] = self.outside
    if self.c.degrade.enabled:
      image = self.degrade(image, rng)
    return image

  def degrade(self, image, rng):
    """Blur, haze, brightness jitter and noise, as set in camera.degrade."""
    d = self.c.degrade
    img = image.astype(np.float32)
    if d.blur_px > 0:
      img = ndimage.gaussian_filter(img, (d.blur_px, d.blur_px, 0))
    if d.haze > 0:
      img = img * (1 - d.haze) + np.asarray(d.haze_rgb, np.float32) * d.haze
    if d.brightness_jitter > 0:
      img = img * (1 + rng.uniform(-d.brightness_jitter, d.brightness_jitter))
    if d.noise_std > 0:
      img = img + rng.normal(0, d.noise_std, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
