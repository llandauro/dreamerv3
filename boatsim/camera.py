"""Down-looking camera: a rotated square crop of the window raster.

Image-up = boat-forward, image-right = boat's starboard side. The crop reads
the raster 1:1 (camera resolution = raster resolution), using the true pose.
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
    res = cfg.derived.camera_m_per_px
    centres = (np.arange(n) + 0.5 - n / 2) * res
    # Body-frame offsets of each image pixel: forward (up) and right.
    self.fwd = -centres[:, None] * np.ones((1, n))   # row 0 = furthest forward
    self.right = np.ones((n, 1)) * centres[None, :]
    self.outside = np.asarray(cfg.world.outside_rgb, np.uint8)

  def footprint_points(self, x, y, psi):
    """Window-frame coordinates (n, n, 2) of every image pixel centre."""
    c, s = np.cos(psi), np.sin(psi)
    # forward = (c, s), right = (-s, c) in the y-down frame.
    px = x + self.fwd * c - self.right * s
    py = y + self.fwd * s + self.right * c
    return np.stack([px, py], -1)

  def observe(self, window, x, y, psi, rng=None):
    pts = self.footprint_points(x, y, psi)
    idx = window.to_px(pts)
    n = window.rgb.shape[0]
    valid = ((idx >= 0) & (idx < n)).all(-1)
    cols = np.clip(idx[..., 0], 0, n - 1)
    rows = np.clip(idx[..., 1], 0, n - 1)
    image = window.rgb[rows, cols]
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
