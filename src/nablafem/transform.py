"""Coordinate transformations from reference elements to parent and physical space."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .element import Reference


class Transform(ABC):
    """Abstract map xi -> y from fromdims to todims."""

    @property
    @abstractmethod
    def fromdims(self) -> int: ...

    @property
    @abstractmethod
    def todims(self) -> int: ...

    @abstractmethod
    def apply(self, xi: np.ndarray) -> np.ndarray:
        """Map points xi of shape (n_pts, fromdims) to (n_pts, todims)."""

    @abstractmethod
    def jacobian(self, xi: np.ndarray) -> np.ndarray:
        """Return Jacobian dy/dxi of shape (n_pts, todims, fromdims)."""

    def eval(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (points, jacobian) at xi."""
        return self.apply(xi), self.jacobian(xi)


@dataclass(frozen=True)
class AffineTransform(Transform):
    """Affine map y = xi @ A.T + b."""

    linear: np.ndarray  # shape (todims, fromdims)
    offset: np.ndarray  # shape (todims,)

    def __post_init__(self) -> None:
        A = np.asarray(self.linear, dtype=np.float64)
        b = np.asarray(self.offset, dtype=np.float64)
        if A.ndim != 2 or b.ndim != 1 or A.shape[0] != b.shape[0]:
            raise ValueError(f"Invalid affine transform shapes: A={A.shape}, b={b.shape}")
        A.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "linear", A)
        object.__setattr__(self, "offset", b)

    @property
    def fromdims(self) -> int:
        return self.linear.shape[1]

    @property
    def todims(self) -> int:
        return self.linear.shape[0]

    def apply(self, xi: np.ndarray) -> np.ndarray:
        return xi @ self.linear.T + self.offset[None, :]

    def jacobian(self, xi: np.ndarray) -> np.ndarray:
        n_pts = xi.shape[0]
        return np.broadcast_to(self.linear[None, :, :], (n_pts, self.todims, self.fromdims)).copy()

    def compose(self, inner: "AffineTransform") -> "AffineTransform":
        """Return self(inner(xi))."""
        return AffineTransform(self.linear @ inner.linear, self.linear @ inner.offset + self.offset)


@dataclass(frozen=True)
class IsoparametricTransform(Transform):
    """Map xi -> sum_a N_a(xi) * x_a using a reference element Lagrange basis."""

    ref: Reference
    degree: int
    coords: np.ndarray  # shape (n_local_nodes, space_dims)

    def __post_init__(self) -> None:
        c = np.asarray(self.coords, dtype=np.float64)
        if c.ndim != 2:
            raise ValueError(f"coords must be 2D, got {c.shape}")
        c.setflags(write=False)
        object.__setattr__(self, "coords", c)

    @property
    def fromdims(self) -> int:
        return self.ref.ndims

    @property
    def todims(self) -> int:
        return self.coords.shape[1]

    def apply(self, xi: np.ndarray) -> np.ndarray:
        N = self.ref.eval_basis("std", self.degree, xi, deriv=0)  # (n_pts, n_nodes)
        return N @ self.coords

    def jacobian(self, xi: np.ndarray) -> np.ndarray:
        dN = self.ref.eval_basis("std", self.degree, xi, deriv=1)  # (n_pts, n_nodes, fromdims)
        # J[p, i, j] = sum_a coords[a, i] * dN[p, a, j]
        return np.einsum("ai,paj->pij", self.coords, dN)


@dataclass(frozen=True)
class ComposedTransform(Transform):
    """Composition outer(inner(xi))."""

    outer: Transform
    inner: Transform

    @property
    def fromdims(self) -> int:
        return self.inner.fromdims

    @property
    def todims(self) -> int:
        return self.outer.todims

    def apply(self, xi: np.ndarray) -> np.ndarray:
        return self.outer.apply(self.inner.apply(xi))

    def jacobian(self, xi: np.ndarray) -> np.ndarray:
        y, J_in = self.inner.eval(xi)
        J_out = self.outer.jacobian(y)
        return np.einsum("pik,pkj->pij", J_out, J_in)

    def eval(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y, J_in = self.inner.eval(xi)
        x, J_out = self.outer.eval(y)
        return x, np.einsum("pik,pkj->pij", J_out, J_in)


def metric_det(jacobian: np.ndarray) -> np.ndarray:
    """Compute the volume/surface Jacobian determinant sqrt(det(J^T J)).

    Parameters
    ----------
    jacobian : np.ndarray
        Shape (n_pts, space_dims, elem_dims).

    Returns
    -------
    np.ndarray of shape (n_pts,).
    """
    n_pts, space_d, elem_d = jacobian.shape
    if elem_d == 0:
        return np.ones(n_pts, dtype=np.float64)
    if space_d == elem_d:
        return np.abs(np.linalg.det(jacobian))
    G = np.einsum("pki,pkj->pij", jacobian, jacobian)
    det_G = np.linalg.det(G)
    return np.sqrt(np.maximum(det_G, 0.0))


def physical_normal(parent_jac: np.ndarray, ref_normal: np.ndarray) -> np.ndarray:
    """Transform an outward reference facet normal to a unit physical normal.

    Uses Nanson's formula: n_phys = normalize(J^{-T} n_ref).
    """
    # parent_jac: (n_pts, D, D)
    # ref_normal: (D,)
    n_pts, space_d, elem_d = parent_jac.shape
    if space_d == elem_d:
        # Solve J^T v = n_ref
        rhs = np.broadcast_to(ref_normal[None, :, None], (n_pts, space_d, 1)).copy()
        v = np.linalg.solve(np.swapaxes(parent_jac, 1, 2), rhs)[..., 0]
    else:
        # Embedded manifold normal fallback via Moore-Penrose pseudoinverse
        pinv_t = np.swapaxes(np.linalg.pinv(parent_jac), 1, 2)
        v = np.einsum("pij,j->pi", pinv_t, ref_normal)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms > 0.0, norms, 1.0)


def grad_to_physical(dN_dxi: np.ndarray, jacobian: np.ndarray) -> np.ndarray:
    """Transform reference gradients (..., n_b, elem_d) to physical gradients (..., n_b, space_d).

    Satisfies dN/dx = dN/dxi @ J^{-1} (or J^+ for embedded manifolds).
    """
    n_pts, space_d, elem_d = jacobian.shape
    if elem_d == 0:
        return np.zeros(dN_dxi.shape[:-1] + (space_d,), dtype=np.float64)
    if space_d == elem_d:
        # Solve J^T g^T = dN^T -> g = dN @ inv(J)
        J_inv = np.linalg.inv(jacobian)  # (n_pts, elem_d, space_d)
        return np.einsum("pna,paj->pnj", dN_dxi, J_inv)
    J_pinv = np.linalg.pinv(jacobian)  # (n_pts, elem_d, space_d)
    return np.einsum("pna,paj->pnj", dN_dxi, J_pinv)
