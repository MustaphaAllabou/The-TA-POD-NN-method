"""
Inflow hydrographs of the two test cases.

Each hydrograph gives
    discharge(t) : the discharge Q(t) imposed at the inflow boundary [m3/s]
    volume(t)    : the inflow volume V_in(t) = integral of Q from 0 to t [m3]

The volume is used later by the mass closure (V_in = water stored in the channel).

Test case A  ->  RampHydrograph      Q(t) = max(Q_max (1 - exp(-t / tau)), Q_min)
Test case B  ->  GaussianHydrograph  Q(t) = Q_b + (Q_max - Q_b) exp(-(t - t_peak)^2 / (2 sigma^2))

Check this file with:   python tapodnn/hydrographs.py
"""
import math

import numpy as np


class RampHydrograph:
    """Test case A: rise towards a plateau Q_max, with rise time tau."""

    def __init__(self, q_max, tau, q_min=1.0):
        self.q_max = q_max      # plateau discharge [m3/s]
        self.tau = tau          # rise time [s]
        self.q_min = q_min      # minimum discharge, avoids Q = 0 at t = 0 [m3/s]

    def discharge(self, t):
        t = np.maximum(t, 0.0)
        return np.maximum(self.q_max * (1.0 - np.exp(-t / self.tau)), self.q_min)

    def volume(self, t):
        # integral of Q_max (1 - exp(-s / tau)) from 0 to t
        # (the minimum flow q_min only acts during the first second: neglected)
        t = np.maximum(t, 0.0)
        return self.q_max * (t - self.tau * (1.0 - np.exp(-t / self.tau)))


class GaussianHydrograph:
    """Test case B: Gaussian flood wave of peak Q_max at t_peak, over a base flow Q_b."""

    def __init__(self, q_max, t_peak, q_base=10.0):
        self.q_max = q_max          # peak discharge [m3/s]
        self.t_peak = t_peak        # time of the peak [s]
        self.q_base = q_base        # base flow [m3/s]
        self.sigma = t_peak / 3.0   # width of the wave [s]

    def discharge(self, t):
        return self.q_base + (self.q_max - self.q_base) * np.exp(
            -(t - self.t_peak) ** 2 / (2.0 * self.sigma ** 2))

    def volume(self, t):
        # integral of the Gaussian from 0 to t, written with the error function erf
        t = np.atleast_1d(np.maximum(t, 0.0)).astype(float)
        s = self.sigma * math.sqrt(2.0)
        erf = np.array([math.erf((ti - self.t_peak) / s) for ti in t])
        v = self.q_base * t + (self.q_max - self.q_base) * self.sigma * math.sqrt(math.pi / 2.0) * (
            erf + math.erf(self.t_peak / s))
        return v if v.size > 1 else v[0]


# ==============================================================================
# Check: the exact volumes must match a numerical integration of the discharge
# ==============================================================================
if __name__ == "__main__":
    for q in (RampHydrograph(q_max=1500.0, tau=900.0),
              GaussianHydrograph(q_max=1500.0, t_peak=1800.0)):
        t = np.linspace(0.0, 7200.0, 200_001)
        Q = q.discharge(t)
        v_numerical = np.sum(0.5 * (Q[1:] + Q[:-1]) * np.diff(t))
        v_exact = q.volume(7200.0)
        print(f"{type(q).__name__:20s} V_in(2 h) = {v_exact/1e6:8.3f} hm3 | "
              f"relative difference with the numerical integral: {abs(v_exact - v_numerical) / v_numerical:.1e}")
