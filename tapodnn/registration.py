"""
Dilation registration (Landau transformation), Sections 3.2-3.3 of the paper.

The wetted region [0, s_f] is mapped onto the fixed interval [0, 1]:

        xi = x / s_f

    to_reference : U(x)  ->  W(xi) = U(xi s_f)
    to_physical  : W(xi) ->  U(x)  = W(x / s_f) if x <= s_f, and exactly 0 beyond the front

Both act on the last axis of an array (the streamwise direction), by linear interpolation.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    """Everything the reduced model needs to know about the mesh."""
    x: np.ndarray        # cell centres in the streamwise direction (nx,) [m]
    xi: np.ndarray       # reference grid on [0, 1] (n_ref,)
    dx: float            # cell sizes [m]
    dy: float
    length: float        # length of the domain [m]
    ny: int              # number of cells across the channel

    @property
    def nx(self):
        return len(self.x)

    @property
    def n_ref(self):
        return len(self.xi)


def make_grid(length, width, nx, ny, n_ref):
    """Grid of a channel of nx x ny cells, with a reference grid of n_ref points."""
    dx = length / nx
    x = (np.arange(nx) + 0.5) * dx
    xi = (np.arange(n_ref) + 0.5) / n_ref
    return Grid(x=x, xi=xi, dx=dx, dy=width / ny, length=length, ny=ny)


def _linear_weights(points, grid):
    """Index i and weight w such that f(point) = (1 - w) f[i] + w f[i + 1]."""
    i = np.clip(np.searchsorted(grid, points) - 1, 0, len(grid) - 2)
    w = np.clip((points - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, w


def to_reference(U, front, grid):
    """Physical field (..., nx) -> reference field (..., n_ref), for a front at s_f = front."""
    i, w = _linear_weights(grid.xi * front, grid.x)
    return U[..., i] * (1.0 - w) + U[..., i + 1] * w


def to_physical(W, front, grid):
    """Reference field (..., n_ref) -> physical field (..., nx), exactly zero beyond the front."""
    front = max(float(front), 1e-6)
    i, w = _linear_weights(grid.x / front, grid.xi)
    return np.where(grid.x <= front, W[..., i] * (1.0 - w) + W[..., i + 1] * w, 0.0)
