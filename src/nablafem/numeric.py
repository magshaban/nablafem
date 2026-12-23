"""Numerical utilities for nablafem."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np


def as_float_array(value: object, ndim: int | None = None) -> np.ndarray:
    """Convert value to a contiguous float64 NumPy array."""
    arr = np.asarray(value, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"Expected array with ndim={ndim}, got shape {arr.shape}")
    return arr


def as_int_array(value: object, ndim: int | None = None) -> np.ndarray:
    """Convert value to a contiguous int64 NumPy array."""
    arr = np.asarray(value, dtype=np.int64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"Expected array with ndim={ndim}, got shape {arr.shape}")
    return arr


def kronecker_delta(dim: int) -> np.ndarray:
    """Return the dim x dim identity tensor."""
    return np.eye(dim, dtype=np.float64)


def levi_civita(dim: int) -> np.ndarray:
    """Return the Levi-Civita antisymmetric tensor in 2D or 3D."""
    if dim == 2:
        return np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    if dim == 3:
        eps = np.zeros((3, 3, 3), dtype=np.float64)
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
        return eps
    raise ValueError(f"Levi-Civita tensor only defined for dim 2 or 3, got {dim}")


@lru_cache(maxsize=64)
def gauss_legendre_unit(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre points and weights on the unit interval [0, 1]."""
    if n_points < 1:
        raise ValueError("n_points must be >= 1")
    pts, wts = np.polynomial.legendre.leggauss(n_points)
    pts_unit = 0.5 * (pts + 1.0)
    wts_unit = 0.5 * wts
    pts_unit.setflags(write=False)
    wts_unit.setflags(write=False)
    return pts_unit, wts_unit


@lru_cache(maxsize=64)
def gauss_jacobi_unit(n_points: int, alpha: float, beta: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gauss-Jacobi quadrature on [0, 1] for weight x^beta (1-x)^alpha.

    Uses the Golub-Welsch tridiagonal Jacobi matrix eigenvalue algorithm.
    """
    if n_points < 1:
        raise ValueError("n_points must be >= 1")
    if n_points == 1:
        x0 = (beta - alpha) / (alpha + beta + 2.0)
        # Map [-1, 1] -> [0, 1]
        pts = np.array([0.5 * (x0 + 1.0)], dtype=np.float64)
        mu0 = (2.0 ** (alpha + beta + 1.0)
               * math.gamma(alpha + 1.0)
               * math.gamma(beta + 1.0)
               / math.gamma(alpha + beta + 2.0))
        wts = np.array([mu0 / (2.0 ** (alpha + beta + 1.0))], dtype=np.float64)
        pts.setflags(write=False)
        wts.setflags(write=False)
        return pts, wts

    ab = alpha + beta
    idx = np.arange(n_points, dtype=np.float64)
    # Diagonal entries on [-1, 1]
    diag = np.zeros(n_points, dtype=np.float64)
    for k in range(n_points):
        if k == 0 and abs(ab) < 1e-14:
            diag[k] = 0.0
        else:
            diag[k] = (beta * beta - alpha * alpha) / ((2.0 * k + ab) * (2.0 * k + ab + 2.0))

    # Off-diagonal entries
    off = np.zeros(n_points - 1, dtype=np.float64)
    for k in range(1, n_points):
        num = 4.0 * k * (k + alpha) * (k + beta) * (k + ab)
        den = ((2.0 * k + ab - 1.0)
               * (2.0 * k + ab) ** 2
               * (2.0 * k + ab + 1.0))
        off[k - 1] = math.sqrt(num / den)

    mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    eigvals, eigvecs = np.linalg.eigh(mat)

    # Integral of t^beta (1-t)^alpha on [0, 1] is Beta(beta+1, alpha+1)
    beta_val = (math.gamma(alpha + 1.0)
                * math.gamma(beta + 1.0)
                / math.gamma(alpha + beta + 2.0))
    pts = 0.5 * (eigvals + 1.0)
    wts = beta_val * (eigvecs[0, :] ** 2)
    pts.setflags(write=False)
    wts.setflags(write=False)
    return pts, wts


@lru_cache(maxsize=64)
def gauss_lobatto_unit(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Lobatto nodes and weights on [0, 1]."""
    if n_points < 2:
        raise ValueError("Gauss-Lobatto requires n_points >= 2")
    if n_points == 2:
        pts = np.array([0.0, 1.0], dtype=np.float64)
        wts = np.array([0.5, 0.5], dtype=np.float64)
    else:
        # Interior nodes are roots of P'_{n-1}(x) on (-1, 1)
        coeffs = np.zeros(n_points, dtype=np.float64)
        coeffs[-1] = 1.0
        dpoly = np.polynomial.legendre.legder(coeffs)
        interior = np.sort(np.polynomial.legendre.legroots(dpoly))
        nodes = np.concatenate(([-1.0], interior, [1.0]))
        p_vals = np.polynomial.legendre.legval(nodes, coeffs)
        weights = 2.0 / (n_points * (n_points - 1) * (p_vals ** 2))
        pts = 0.5 * (nodes + 1.0)
        wts = 0.5 * weights
    pts.setflags(write=False)
    wts.setflags(write=False)
    return pts, wts


def equispaced_1d(degree: int) -> np.ndarray:
    """Return degree + 1 equispaced nodes in [0, 1]."""
    if degree == 0:
        return np.array([0.5], dtype=np.float64)
    return np.linspace(0.0, 1.0, degree + 1, dtype=np.float64)


def lagrange_1d(nodes: np.ndarray, x: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate 1D Lagrange basis polynomials (or their derivatives) at x.

    Returns array of shape (len(x), len(nodes)).
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(nodes)
    if deriv < 0:
        raise ValueError("deriv must be >= 0")
    if n == 1:
        if deriv == 0:
            return np.ones((len(x), 1), dtype=np.float64)
        return np.zeros((len(x), 1), dtype=np.float64)

    # Build monomial coefficients via polyfromroots for numerical stability at low/moderate degree
    out = np.empty((len(x), n), dtype=np.float64)
    for i in range(n):
        others = np.delete(nodes, i)
        denom = float(np.prod(nodes[i] - others))
        coeffs = np.poly(others) / denom  # highest power first
        if deriv > 0:
            coeffs = np.polyder(coeffs, m=deriv)
        out[:, i] = np.polyval(coeffs, x)
    return out


def bernstein_1d(degree: int, x: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate 1D Bernstein polynomials of given degree (or derivatives) at x.

    Returns array of shape (len(x), degree + 1).
    """
    x = np.asarray(x, dtype=np.float64)
    if deriv == 0:
        out = np.empty((len(x), degree + 1), dtype=np.float64)
        one_minus_x = 1.0 - x
        for i in range(degree + 1):
            c = math.comb(degree, i)
            out[:, i] = c * (x ** i) * (one_minus_x ** (degree - i))
        return out
    if deriv > degree:
        return np.zeros((len(x), degree + 1), dtype=np.float64)
    prev = bernstein_1d(degree - 1, x, deriv=deriv - 1)
    out = np.zeros((len(x), degree + 1), dtype=np.float64)
    out[:, :-1] -= prev
    out[:, 1:] += prev
    return degree * out


def bspline_1d(knots: Sequence[float], degree: int, x: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate clamped 1D B-spline basis functions using Cox-de Boor recursion.

    Parameters
    ----------
    knots : sequence of float
        Full non-decreasing knot vector of length n_basis + degree + 1.
    degree : int
        Polynomial degree p >= 0.
    x : np.ndarray
        Evaluation points of shape (n_pts,).
    deriv : int
        Derivative order >= 0.

    Returns
    -------
    np.ndarray of shape (n_pts, n_basis).
    """
    k = np.asarray(knots, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_basis = len(k) - degree - 1
    if n_basis <= 0:
        raise ValueError("Invalid knot vector length for degree")
    if deriv > degree:
        return np.zeros((len(x), n_basis), dtype=np.float64)

    if deriv > 0:
        lower = bspline_1d(k, degree - 1, x, deriv=deriv - 1)
        # Note: lower has shape (len(x), n_basis + 1) because degree dropped by 1
        # Wait: use trimmed knot vector k[1:-1] or keep index alignment:
        # Actually B_{i, p}'(x) = p/(k_{i+p} - k_i) B_{i, p-1}(x) - p/(k_{i+p+1} - k_{i+1}) B_{i+1, p-1}(x)
        # With knots k, B_{i, p-1} uses k[i:i+p+1], and bspline_1d(k, p-1) has len(k)-p = n_basis+1 functions.
        out = np.zeros((len(x), n_basis), dtype=np.float64)
        for i in range(n_basis):
            d1 = k[i + degree] - k[i]
            if d1 > 0.0:
                out[:, i] += (degree / d1) * lower[:, i]
            d2 = k[i + degree + 1] - k[i + 1]
            if d2 > 0.0:
                out[:, i] -= (degree / d2) * lower[:, i + 1]
        return out

    # Order 0 (piecewise constant); right endpoint included in last non-empty span
    n_spans = len(k) - 1
    N = np.zeros((len(x), n_spans), dtype=np.float64)
    x_max = k[-1]
    for i in range(n_spans):
        if k[i + 1] > k[i]:
            mask = (x >= k[i]) & (x < k[i + 1])
            if np.isclose(k[i + 1], x_max):
                mask = mask | (x == x_max)
            N[mask, i] = 1.0

    for p in range(1, degree + 1):
        N_next = np.zeros((len(x), len(k) - p - 1), dtype=np.float64)
        for i in range(N_next.shape[1]):
            d1 = k[i + p] - k[i]
            if d1 > 0.0:
                N_next[:, i] += ((x - k[i]) / d1) * N[:, i]
            d2 = k[i + p + 1] - k[i + 1]
            if d2 > 0.0:
                N_next[:, i] += ((k[i + p + 1] - x) / d2) * N[:, i + 1]
        N = N_next
    return N


def multi_indices(ndims: int, total_degree: int) -> list[tuple[int, ...]]:
    """Generate all non-negative integer tuples of length ndims summing to <= total_degree."""
    if ndims == 0:
        return [()]
    if ndims == 1:
        return [(i,) for i in range(total_degree + 1)]
    result: list[tuple[int, ...]] = []
    for i in range(total_degree + 1):
        for tail in multi_indices(ndims - 1, total_degree - i):
            result.append((i,) + tail)
    return result


def simplex_equispaced_nodes(ndims: int, degree: int) -> np.ndarray:
    """Return equispaced Lagrange nodes on the unit ndims-simplex."""
    if degree == 0:
        return np.full((1, ndims), 1.0 / (ndims + 1), dtype=np.float64)
    idx = multi_indices(ndims, degree)
    return np.array(idx, dtype=np.float64) / float(degree)


def kron_all(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Return the Kronecker product of a sequence of 1D arrays."""
    out = arrays[0]
    for arr in arrays[1:]:
        out = np.kron(out, arr)
    return out
