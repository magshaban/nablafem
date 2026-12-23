"""Quadrature and evaluation point sets on reference elements."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import numpy as np

from .numeric import gauss_jacobi_unit, gauss_legendre_unit, gauss_lobatto_unit


@dataclass(frozen=True)
class Points:
    """Evaluation points (and optional quadrature weights) on a reference element.

    Attributes
    ----------
    coords : np.ndarray
        Reference coordinates of shape (n_points, ndims).
    weights : np.ndarray | None
        Integration weights of shape (n_points,), or None for non-quadrature sets.
    """

    coords: np.ndarray
    weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        c = np.asarray(self.coords, dtype=np.float64)
        if c.ndim != 2:
            raise ValueError(f"coords must be 2D (n_pts, ndims), got {c.shape}")
        c.setflags(write=False)
        object.__setattr__(self, "coords", c)
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=np.float64)
            if w.ndim != 1 or len(w) != len(c):
                raise ValueError("weights must be 1D with same length as coords")
            w.setflags(write=False)
            object.__setattr__(self, "weights", w)

    @property
    def npoints(self) -> int:
        return self.coords.shape[0]

    @property
    def ndims(self) -> int:
        return self.coords.shape[1]


def point_quadrature() -> Points:
    """Single point on the 0D reference element."""
    return Points(np.zeros((1, 0), dtype=np.float64), np.ones(1, dtype=np.float64))


@lru_cache(maxsize=64)
def gauss_hypercube(ndims: int, degree: int) -> Points:
    """Tensor-product Gauss-Legendre quadrature exact for polynomial degree on [0, 1]^ndims."""
    if ndims == 0:
        return point_quadrature()
    order = max(1, (degree + 2) // 2)
    p1d, w1d = gauss_legendre_unit(order)
    if ndims == 1:
        return Points(p1d[:, None], w1d)
    grids = np.meshgrid(*([p1d] * ndims), indexing="ij")
    coords = np.stack([g.ravel() for g in grids], axis=-1)
    weights = w1d
    for _ in range(ndims - 1):
        weights = np.kron(weights, w1d)
    return Points(coords, weights)


@lru_cache(maxsize=64)
def lobatto_hypercube(ndims: int, degree: int) -> Points:
    """Tensor-product Gauss-Lobatto quadrature on [0, 1]^ndims."""
    if ndims == 0:
        return point_quadrature()
    n = max(2, (degree + 3) // 2)
    p1d, w1d = gauss_lobatto_unit(n)
    if ndims == 1:
        return Points(p1d[:, None], w1d)
    grids = np.meshgrid(*([p1d] * ndims), indexing="ij")
    coords = np.stack([g.ravel() for g in grids], axis=-1)
    weights = w1d
    for _ in range(ndims - 1):
        weights = np.kron(weights, w1d)
    return Points(coords, weights)


def _triangle_duffy(order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Duffy-collapsed Gauss-Jacobi quadrature on the unit triangle.

    Exact for polynomials of total degree <= 2*order - 1.
    Maps (u, v) in [0, 1]^2 -> (u, (1 - u)*v) with Jacobian (1 - u).
    """
    u, wu = gauss_jacobi_unit(order, alpha=0.0, beta=1.0)
    # Wait: integral_0^1 integral_0^(1-x) f(x, y) dy dx
    # Let y = (1 - x) * v -> dy = (1 - x) dv
    # So integral_0^1 (1 - x) [integral_0^1 f(x, (1-x)v) dv] dx
    # Weight on x is (1 - x)^1 * x^0 -> alpha=1.0, beta=0.0!
    x, wx = gauss_jacobi_unit(order, alpha=1.0, beta=0.0)
    v, wv = gauss_legendre_unit(order)
    coords = []
    weights = []
    for xi, wxi in zip(x, wx):
        for vj, wvj in zip(v, wv):
            coords.append([xi, (1.0 - xi) * vj])
            weights.append(wxi * wvj)
    return np.array(coords, dtype=np.float64), np.array(weights, dtype=np.float64)


@lru_cache(maxsize=64)
def gauss_triangle(degree: int) -> Points:
    """Quadrature rule on the unit triangle {(x, y): x>=0, y>=0, x+y<=1}.

    Uses compact symmetric rules for low degrees and Duffy Gauss-Jacobi otherwise.
    Weights sum to the reference triangle area 0.5.
    """
    if degree <= 1:
        coords = np.array([[1.0 / 3.0, 1.0 / 3.0]])
        weights = np.array([0.5])
        return Points(coords, weights)
    if degree == 2:
        coords = np.array([
            [1.0 / 6.0, 1.0 / 6.0],
            [2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0],
        ])
        weights = np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
        return Points(coords, weights)
    if degree == 3:
        coords = np.array([
            [1.0 / 3.0, 1.0 / 3.0],
            [0.6, 0.2],
            [0.2, 0.6],
            [0.2, 0.2],
        ])
        weights = np.array([-27.0 / 96.0, 25.0 / 96.0, 25.0 / 96.0, 25.0 / 96.0])
        return Points(coords, weights)
    if degree == 4:
        a = 0.091576213509771
        b = 0.816847572980459
        c = 0.445948490915965
        d = 0.108103018168070
        w1 = 0.109951743655322 * 0.5
        w2 = 0.223381589678011 * 0.5
        coords = np.array([
            [a, a], [b, a], [a, b],
            [c, c], [d, c], [c, d],
        ])
        weights = np.array([w1, w1, w1, w2, w2, w2])
        return Points(coords, weights)
    order = max(1, (degree + 2) // 2)
    coords, weights = _triangle_duffy(order)
    return Points(coords, weights)


def _tet_duffy(order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Duffy-collapsed Gauss-Jacobi quadrature on the unit tetrahedron.

    Integral_0^1 (1-x)^2 dx Integral_0^1 (1-u) du Integral_0^1 dv f(x, (1-x)u, (1-x)(1-u)v)
    """
    x, wx = gauss_jacobi_unit(order, alpha=2.0, beta=0.0)
    u, wu = gauss_jacobi_unit(order, alpha=1.0, beta=0.0)
    v, wv = gauss_legendre_unit(order)
    coords = []
    weights = []
    for xi, wxi in zip(x, wx):
        omx = 1.0 - xi
        for uj, wuj in zip(u, wu):
            omu = 1.0 - uj
            for vk, wvk in zip(v, wv):
                coords.append([xi, omx * uj, omx * omu * vk])
                weights.append(wxi * wuj * wvk)
    return np.array(coords, dtype=np.float64), np.array(weights, dtype=np.float64)


@lru_cache(maxsize=64)
def gauss_tetrahedron(degree: int) -> Points:
    """Quadrature rule on the unit tetrahedron {(x,y,z): x,y,z>=0, x+y+z<=1}.

    Weights sum to the reference tetrahedron volume 1/6.
    """
    if degree <= 1:
        coords = np.array([[0.25, 0.25, 0.25]])
        weights = np.array([1.0 / 6.0])
        return Points(coords, weights)
    if degree == 2:
        a = (5.0 - np.sqrt(5.0)) / 20.0
        b = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
        coords = np.array([
            [a, a, a],
            [b, a, a],
            [a, b, a],
            [a, a, b],
        ])
        weights = np.full(4, 1.0 / 24.0)
        return Points(coords, weights)
    if degree == 3:
        coords = np.array([
            [0.25, 0.25, 0.25],
            [0.5, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 0.5, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 0.5],
            [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0],
        ])
        weights = np.array([-4.0 / 30.0, 9.0 / 120.0, 9.0 / 120.0, 9.0 / 120.0, 9.0 / 120.0])
        return Points(coords, weights)
    order = max(1, (degree + 2) // 2)
    coords, weights = _tet_duffy(order)
    return Points(coords, weights)


def uniform_hypercube(ndims: int, n_per_axis: int = 2) -> Points:
    """Equispaced evaluation grid on [0, 1]^ndims (no quadrature weights)."""
    if ndims == 0:
        return Points(np.zeros((1, 0), dtype=np.float64), None)
    p1d = np.linspace(0.0, 1.0, max(2, n_per_axis))
    if ndims == 1:
        return Points(p1d[:, None], None)
    grids = np.meshgrid(*([p1d] * ndims), indexing="ij")
    coords = np.stack([g.ravel() for g in grids], axis=-1)
    return Points(coords, None)
