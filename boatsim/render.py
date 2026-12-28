"""Top-down debug view: window raster, seen area, survey area, fence, path and
current footprint. Settings: env.yaml -> render."""

import numpy as np
from PIL import Image, ImageDraw


def render_topdown(env):
  cfg, win = env.cfg, env.window
  r = cfg.render
  rgb = win.rgb.astype(np.float32)
  # Tint seen cells (upsampled from the coverage grid to raster pixels).
  # Raster pixel centre -> coverage cell, per axis (the raster has the map's
  # own resolution, env plan §12.2 B).
  cov = env.coverage
  centres = (np.arange(win.rgb.shape[0]) + 0.5) * win.res - win.margin_m
  cell = np.floor(centres / cov.cell_m).astype(np.int64)
  inside = (cell >= 0) & (cell < cov.n)
  cell = np.clip(cell, 0, cov.n - 1)
  seen = cov.seen[np.ix_(cell, cell)] & inside[:, None] & inside[None, :]
  rgb[seen] = rgb[seen] * (1 - r.seen_tint) + 255 * r.seen_tint * np.array(
      [1.0, 0.9, 0.2])
  img = Image.fromarray(rgb.astype(np.uint8))
  scale = r.size_px / img.width
  img = img.resize((r.size_px, r.size_px), Image.NEAREST)
  draw = ImageDraw.Draw(img)

  def px(xy):
    return tuple(((np.asarray(xy) + win.margin_m) / win.res * scale).tolist())

  area, fence = cfg.world.area_m, cfg.world.hard_boundary_m
  draw.rectangle([px((0, 0)), px((area, area))], outline=(255, 255, 255))
  draw.rectangle([px((-fence, -fence)), px((area + fence, area + fence))],
                 outline=(255, 60, 60))
  if len(env.path) > 1:
    draw.line([px(p) for p in env.path], fill=tuple(r.path_rgb), width=1)
  s = env.dynamics.state
  corners = env.camera.footprint_points(s.x, s.y, s.psi)
  n = corners.shape[0] - 1
  quad = [corners[0, 0], corners[0, n], corners[n, n], corners[n, 0]]
  draw.polygon([px(q) for q in quad], outline=(0, 255, 0))
  nose = s.pos + env.camera.footprint / 2 * np.array(
      [np.cos(s.psi), np.sin(s.psi)])
  draw.line([px(s.pos), px(nose)], fill=(0, 255, 0), width=2)
  return np.array(img)
