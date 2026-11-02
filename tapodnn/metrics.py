"""
Error measures (Section 3.8 of the paper), accumulated scenario by scenario over the test set.

    h, hu        relative L2 errors  sqrt( sum ||u - u_pred||^2 / sum ||u||^2 )  over all test snapshots
    front_mean, front_max   error on the front position [m]
    mass         mean relative error on the volume of water
    negative     fraction of the cells with a predicted depth below -1 cm
"""
import numpy as np


def detect_front(h_row, x, dx, threshold=0.05):
    """Downstream edge of the last cell with h > threshold [m] (same rule as the solver)."""
    wet = np.flatnonzero(h_row > threshold)
    return x[wet[-1]] + 0.5 * dx if wet.size else 0.0


class ErrorAccumulator:
    """Accumulates the errors of several variants (POD-NN, TA-POD-NN, ...)."""

    def __init__(self, grid):
        self.grid = grid
        self.norm = np.zeros(3)
        self.squares, self.fronts, self.masses, self.negative, self.cells = {}, {}, {}, {}, {}

    def add_norm(self, true):
        """Norm of the true fields of one test scenario (once per scenario)."""
        self.norm += (true ** 2).sum(axis=(0, 2, 3))

    def add(self, name, true, predicted, true_front, predicted_front=None):
        """true, predicted (n, 3, ny, nx); fronts (n,). predicted_front=None: detected on h."""
        g = self.grid
        if name not in self.squares:
            self.squares[name] = np.zeros(3)
            self.fronts[name], self.masses[name] = [], []
            self.negative[name] = self.cells[name] = 0
        self.squares[name] += ((predicted - true) ** 2).sum(axis=(0, 2, 3))
        if predicted_front is None:
            predicted_front = np.array([detect_front(p[0, g.ny // 2], g.x, g.dx) for p in predicted])
        self.fronts[name] += list(np.abs(predicted_front - true_front))
        v_true = true[:, 0].sum(axis=(1, 2)) * g.dx * g.dy
        v_pred = predicted[:, 0].sum(axis=(1, 2)) * g.dx * g.dy
        self.masses[name] += list(np.abs(v_pred - v_true) / v_true)
        self.negative[name] += int((predicted[:, 0] < -0.01).sum())
        self.cells[name] += predicted[:, 0].size

    def results(self):
        """name -> {h, hu, front_mean, front_max, mass, negative}."""
        out = {}
        for name in self.squares:
            e = np.sqrt(self.squares[name] / self.norm)
            out[name] = dict(h=float(e[0]), hu=float(e[1]),
                             front_mean=float(np.mean(self.fronts[name])),
                             front_max=float(np.max(self.fronts[name])),
                             mass=float(np.mean(self.masses[name])),
                             negative=self.negative[name] / self.cells[name])
        return out
