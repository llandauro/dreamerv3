"""Dataset name -> builder class (data plan §9). A builder takes (cfg, log) and offers
index() for S1 and build_flight() for S2-S9."""


def builder(name):
  if name == 'seatizen':
    from boatsim.data.seatizen import Builder
    return Builder
  raise ValueError(f'no map builder for dataset {name!r} (known: seatizen)')
