"""S3: water depth under the boat per frame (data plan §5, check C6).

depth.source: frames uses each frame's GPSAltitude, the raw echosounder range (m below the
transducer, negative down), interpolated by Seatizen at the frame time: the depth the camera
had when the frame was labelled, and the value the footprint 0.86 x depth was measured against
(C7). The session bathy raster (depth.source: raster) holds Depth_corr, the seafloor's elevation
above the RAR07 geoid, not a depth (C6); turning it into depth needs the water level per fix, which
is not built.
"""

import numpy as np


def frame_depth(frames, dcfg):
  """Depth in metres (positive down) per frame; NaN where unknown or outside depth.valid_m."""
  if dcfg.source != 'frames':
    raise NotImplementedError(
        f"depth.source {dcfg.source!r} is not built; only 'frames' is (data plan S3, C6)")
  if 'GPSAltitude' not in frames:
    return np.full(len(frames), np.nan, np.float32)
  d = -frames.GPSAltitude.to_numpy(np.float64)
  lo, hi = dcfg.valid_m
  d[~((d >= lo) & (d <= hi))] = np.nan
  return d.astype(np.float32)
