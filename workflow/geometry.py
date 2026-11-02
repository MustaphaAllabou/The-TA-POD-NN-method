"""
Step 'geometry': figure of the channel, and bankfull discharge of the main channel
(Manning formula with the water at the top of the banks): above it, water spreads
on the floodplains.
"""
import os

import numpy as np

from cases import CASES, RESULTS, make_solver
from figures import fig_geometry


def run(case):
    p = CASES[case]
    width = p["channel"][1] - p["channel"][0]
    area = width * p["bank_height"]
    radius = area / (width + 2.0 * p["bank_height"])
    q_bankfull = area * radius ** (2.0 / 3.0) * np.sqrt(p["bed_slope"]) / p["manning_channel"]
    print(f"Main channel {width:.0f} m wide, banks {p['bank_height']:.0f} m high: "
          f"bankfull discharge = {q_bankfull:.0f} m3/s "
          f"(sampled peaks: {p['q_max_range'][0]:.0f} to {p['q_max_range'][1]:.0f} m3/s)")
    fig_geometry.plot(make_solver(case), p, os.path.join(RESULTS, case, "figures"))
