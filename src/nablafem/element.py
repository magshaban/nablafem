"""Reference finite elements and polynomial shape-function evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Tuple

import numpy as np

from .numeric import (
    bernstein_1d,
    equispaced_1d,
    lagrange_1d,
    multi_indices,
    simplex_equispaced_nodes,
)
from .points import (
    Points,
    gauss_hypercube,
    gauss_tetrahedron,
    gauss_triangle,
    lobatto_hypercube,
    point_quadrature,
    uniform_hypercube,
)


def _simplex_monomial_basis(xi: np.ndarray, exps: list[tuple[int, ...]]) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate monomials and their gradients at points xi of shape (n_pts, ndims)."""
    n_pts, ndims = xi.shape
    n_b = len(exps)
    vals = np.ones((n_pts, n_b), dtype=np.float64)
    grads = np.zeros((n_pts, n_b, ndims), dtype=np.float64)
    for j, alpha in enumerate(exps):
        v = np.ones(n_pts, dtype=np.float64)
        for d, p in enumerate(alpha):
            if p > 0:
                v *= xi[:, d] ** p
        vals[:, j] = v
        for d, p in enumerate(alpha):
            if p == 0:
                continue
            g = np.full(n_pts, float(p), dtype=np.float64)
            for k, q in enumerate(alpha):
                power = q - 1 if k == d else q
                if power > 0:
                    g *= xi[:, k] ** power
            grads[:, j, d] = g
    return vals, grads


@lru_cache(maxsize=64)
def _simplex_vandermonde_inv(ndims: int, degree: int) -> np.ndarray:
    """Return inverse Vandermonde matrix for Lagrange nodes on the unit simplex."""
    nodes = simplex_equispaced_nodes(ndims, degree)
    exps = multi_indices(ndims, degree)
    V, _ = _simplex_monomial_basis(nodes, exps)
    return np.linalg.inv(V)


def _simplex_lagrange(ndims: int, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate Lagrange basis or first gradient on a unit simplex."""
    exps = multi_indices(ndims, degree)
    V_inv = _simplex_vandermonde_inv(ndims, degree)
    vals, grads = _simplex_monomial_basis(xi, exps)
    if deriv == 0:
        return vals @ V_inv
    if deriv == 1:
        return np.einsum("pjd,jn->pnd", grads, V_inv)
    raise NotImplementedError("Only deriv=0 or 1 supported for simplex Lagrange basis")


def _simplex_bernstein(ndims: int, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Evaluate Bernstein polynomials or first gradient on a unit simplex."""
    import math

    n_pts = xi.shape[0]
    # Barycentric coordinates: lam_0 = 1 - sum(xi), lam_1 = xi_0, ...
    lam = np.empty((n_pts, ndims + 1), dtype=np.float64)
    lam[:, 0] = 1.0 - np.sum(xi, axis=1)
    lam[:, 1:] = xi
    # Gradient of barycentric coords w.r.t. xi: d(lam_0)/dxi = -1, d(lam_{d+1})/dxi_k = delta_{d,k}
    dlam = np.zeros((ndims + 1, ndims), dtype=np.float64)
    dlam[0, :] = -1.0
    for d in range(ndims):
        dlam[d + 1, d] = 1.0

    # All (ndims + 1)-tuples summing to degree
    tuples: list[tuple[int, ...]] = []
    for tail in multi_indices(ndims, degree):
        tuples.append((degree - sum(tail),) + tail)

    fact_deg = math.factorial(degree)
    if deriv == 0:
        out = np.empty((n_pts, len(tuples)), dtype=np.float64)
        for j, alpha in enumerate(tuples):
            coeff = fact_deg
            for a in alpha:
                coeff //= math.factorial(a)
            v = np.full(n_pts, float(coeff), dtype=np.float64)
            for k, a in enumerate(alpha):
                if a > 0:
                    v *= lam[:, k] ** a
            out[:, j] = v
        return out
    if deriv == 1:
        out = np.zeros((n_pts, len(tuples), ndims), dtype=np.float64)
        for j, alpha in enumerate(tuples):
            coeff = fact_deg
            for a in alpha:
                coeff //= math.factorial(a)
            for k, a in enumerate(alpha):
                if a == 0:
                    continue
                term = np.full(n_pts, float(coeff * a), dtype=np.float64)
                for m, b in enumerate(alpha):
                    power = b - 1 if m == k else b
                    if power > 0:
                        term *= lam[:, m] ** power
                out[:, j, :] += term[:, None] * dlam[k, :][None, :]
        return out
    raise NotImplementedError("Only deriv=0 or 1 supported for simplex Bernstein basis")


class Reference(ABC):
    """Abstract base class for a reference finite element."""

    @property
    @abstractmethod
    def ndims(self) -> int: ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def volume(self) -> float: ...

    @property
    @abstractmethod
    def vertices(self) -> np.ndarray:
        """Corner vertices in reference coordinates, shape (n_vertices, ndims)."""

    @property
    @abstractmethod
    def edge_refs(self) -> Tuple["Reference", ...]:
        """Codimension-1 facet reference elements."""

    @property
    @abstractmethod
    def edge_transforms(self) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
        """Affine maps (A, b) mapping facet coords eta to parent coords xi = A @ eta + b."""

    @property
    @abstractmethod
    def edge_normals(self) -> Tuple[np.ndarray, ...]:
        """Outward unit normals in reference space for each facet."""

    @abstractmethod
    def getpoints(self, scheme: str, degree: int) -> Points:
        """Return quadrature or plotting points on this reference element."""

    @abstractmethod
    def eval_basis(self, basis_type: str, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
        """Evaluate shape functions (deriv=0) or reference gradients (deriv=1).

        Returns
        -------
        np.ndarray
            Shape (n_pts, n_basis) for deriv=0, or (n_pts, n_basis, ndims) for deriv=1.
        """

    @abstractmethod
    def local_nodes(self, degree: int) -> np.ndarray:
        """Return local Lagrange node coordinates in reference space."""

    def n_basis(self, basis_type: str, degree: int) -> int:
        return self.local_nodes(degree).shape[0]

    @property
    @abstractmethod
    def vtk_cell_type(self) -> int:
        """VTK cell type code for linear elements (for VTU export)."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class PointReference(Reference):
    """0D point reference element."""

    ndims = 0
    name = "point"
    volume = 1.0
    vtk_cell_type = 1  # VTK_VERTEX

    @property
    def vertices(self) -> np.ndarray:
        return np.zeros((1, 0), dtype=np.float64)

    @property
    def edge_refs(self) -> Tuple[Reference, ...]:
        return ()

    @property
    def edge_transforms(self) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
        return ()

    @property
    def edge_normals(self) -> Tuple[np.ndarray, ...]:
        return ()

    def getpoints(self, scheme: str, degree: int) -> Points:
        return point_quadrature()

    def eval_basis(self, basis_type: str, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
        n_pts = xi.shape[0]
        if deriv == 0:
            return np.ones((n_pts, 1), dtype=np.float64)
        return np.zeros((n_pts, 1, 0), dtype=np.float64)

    def local_nodes(self, degree: int) -> np.ndarray:
        return self.vertices


class LineReference(Reference):
    """1D unit interval reference element [0, 1]."""

    ndims = 1
    name = "line"
    volume = 1.0
    vtk_cell_type = 3  # VTK_LINE

    @property
    def vertices(self) -> np.ndarray:
        return np.array([[0.0], [1.0]], dtype=np.float64)

    @property
    def edge_refs(self) -> Tuple[Reference, ...]:
        pt = PointReference()
        return (pt, pt)

    @property
    def edge_transforms(self) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
        A = np.zeros((1, 0), dtype=np.float64)
        return ((A, np.array([0.0])), (A, np.array([1.0])))

    @property
    def edge_normals(self) -> Tuple[np.ndarray, ...]:
        return (np.array([-1.0]), np.array([1.0]))

    def getpoints(self, scheme: str, degree: int) -> Points:
        if scheme == "gauss":
            return gauss_hypercube(1, degree)
        if scheme == "lobatto":
            return lobatto_hypercube(1, degree)
        if scheme == "uniform":
            return uniform_hypercube(1, max(2, degree + 1))
        raise ValueError(f"Unknown quadrature scheme: {scheme!r}")

    def local_nodes(self, degree: int) -> np.ndarray:
        return equispaced_1d(degree)[:, None]

    def eval_basis(self, basis_type: str, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
        x = xi[:, 0]
        if basis_type in ("std", "lagrange", "discont"):
            if deriv == 0:
                return lagrange_1d(equispaced_1d(degree), x, deriv=0)
            if deriv == 1:
                return lagrange_1d(equispaced_1d(degree), x, deriv=1)[:, :, None]
        elif basis_type == "bernstein":
            if deriv == 0:
                return bernstein_1d(degree, x, deriv=0)
            if deriv == 1:
                return bernstein_1d(degree, x, deriv=1)[:, :, None]
        raise ValueError(f"Unsupported basis_type={basis_type!r} or deriv={deriv} for LineReference")


class HypercubeReference(Reference):
    """Tensor-product hypercube reference element [0, 1]^ndims (ndims = 2 or 3)."""

    def __init__(self, ndims: int) -> None:
        if ndims not in (2, 3):
            raise ValueError(f"HypercubeReference expects ndims 2 or 3, got {ndims}")
        self._ndims = ndims

    @property
    def ndims(self) -> int:
        return self._ndims

    @property
    def name(self) -> str:
        return "square" if self._ndims == 2 else "cube"

    @property
    def volume(self) -> float:
        return 1.0

    @property
    def vtk_cell_type(self) -> int:
        return 9 if self._ndims == 2 else 12  # VTK_QUAD / VTK_HEXAHEDRON

    @property
    def vertices(self) -> np.ndarray:
        if self._ndims == 2:
            # Counter-clockwise VTK_QUAD ordering
            return np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        # VTK_HEXAHEDRON ordering
        return np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ], dtype=np.float64)

    @property
    def edge_refs(self) -> Tuple[Reference, ...]:
        sub = LineReference() if self._ndims == 2 else HypercubeReference(2)
        return tuple(sub for _ in range(2 * self._ndims))

    @property
    def edge_transforms(self) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
        # Order: axis 0 at 0, axis 0 at 1, axis 1 at 0, axis 1 at 1, ...
        d = self._ndims
        transforms = []
        for axis in range(d):
            A = np.zeros((d, d - 1), dtype=np.float64)
            col = 0
            for row in range(d):
                if row != axis:
                    A[row, col] = 1.0
                    col += 1
            for side in (0.0, 1.0):
                b = np.zeros(d, dtype=np.float64)
                b[axis] = side
                transforms.append((A, b))
        return tuple(transforms)

    @property
    def edge_normals(self) -> Tuple[np.ndarray, ...]:
        d = self._ndims
        normals = []
        for axis in range(d):
            for sign in (-1.0, 1.0):
                n = np.zeros(d, dtype=np.float64)
                n[axis] = sign
                normals.append(n)
        return tuple(normals)

    def getpoints(self, scheme: str, degree: int) -> Points:
        if scheme == "gauss":
            return gauss_hypercube(self._ndims, degree)
        if scheme == "lobatto":
            return lobatto_hypercube(self._ndims, degree)
        if scheme == "uniform":
            return uniform_hypercube(self._ndims, max(2, degree + 1))
        raise ValueError(f"Unknown quadrature scheme: {scheme!r}")

    def local_nodes(self, degree: int) -> np.ndarray:
        # Lexicographic (ij) ordering matching tensor-product basis
        p1d = equispaced_1d(degree)
        grids = np.meshgrid(*([p1d] * self._ndims), indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=-1)

    def eval_basis(self, basis_type: str, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
        n_pts = xi.shape[0]
        d = self._ndims
        if basis_type in ("std", "lagrange", "discont"):
            nodes = equispaced_1d(degree)
            vals_1d = [lagrange_1d(nodes, xi[:, a], deriv=0) for a in range(d)]
            ders_1d = [lagrange_1d(nodes, xi[:, a], deriv=1) for a in range(d)] if deriv == 1 else None
        elif basis_type == "bernstein":
            vals_1d = [bernstein_1d(degree, xi[:, a], deriv=0) for a in range(d)]
            ders_1d = [bernstein_1d(degree, xi[:, a], deriv=1) for a in range(d)] if deriv == 1 else None
        else:
            raise ValueError(f"Unsupported basis_type={basis_type!r} for {self.name}")

        def _tensor_prod(factors: list[np.ndarray]) -> np.ndarray:
            out = factors[0]
            for f in factors[1:]:
                out = (out[:, :, None] * f[:, None, :]).reshape(n_pts, -1)
            return out

        if deriv == 0:
            return _tensor_prod(vals_1d)
        if deriv == 1 and ders_1d is not None:
            n_b = vals_1d[0].shape[1] ** d
            grad = np.empty((n_pts, n_b, d), dtype=np.float64)
            for a in range(d):
                factors = [ders_1d[k] if k == a else vals_1d[k] for k in range(d)]
                grad[:, :, a] = _tensor_prod(factors)
            return grad
        raise NotImplementedError("Only deriv=0 or 1 supported")


class TriangleReference(Reference):
    """2D unit triangle reference element: x >= 0, y >= 0, x + y <= 1."""

    ndims = 2
    name = "triangle"
    volume = 0.5
    vtk_cell_type = 5  # VTK_TRIANGLE

    @property
    def vertices(self) -> np.ndarray:
        return np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    @property
    def edge_refs(self) -> Tuple[Reference, ...]:
        line = LineReference()
        return (line, line, line)

    @property
    def edge_transforms(self) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
        # Edge 0: y=0 (v0 -> v1), Edge 1: hypotenuse (v1 -> v2), Edge 2: x=0 (v2 -> v0)
        return (
            (np.array([[1.0], [0.0]]), np.array([0.0, 0.0])),
            (np.array([[-1.0], [1.0]]), np.array([1.0, 0.0])),
            (np.array([[0.0], [-1.0]]), np.array([0.0, 1.0])),
        )

    @property
    def edge_normals(self) -> Tuple[np.ndarray, ...]:
        s = 1.0 / np.sqrt(2.0)
        return (
            np.array([0.0, -1.0]),
            np.array([s, s]),
            np.array([-1.0, 0.0]),
        )

    def getpoints(self, scheme: str, degree: int) -> Points:
        if scheme in ("gauss", "lobatto"):
            return gauss_triangle(degree)
        if scheme == "uniform":
            return Points(simplex_equispaced_nodes(2, max(1, degree)), None)
        raise ValueError(f"Unknown quadrature scheme: {scheme!r}")

    def local_nodes(self, degree: int) -> np.ndarray:
        return simplex_equispaced_nodes(2, degree)

    def eval_basis(self, basis_type: str, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
        if basis_type in ("std", "lagrange", "discont"):
            return _simplex_lagrange(2, degree, xi, deriv=deriv)
        if basis_type == "bernstein":
            return _simplex_bernstein(2, degree, xi, deriv=deriv)
        raise ValueError(f"Unsupported basis_type={basis_type!r} for TriangleReference")


class TetrahedronReference(Reference):
    """3D unit tetrahedron reference element: x,y,z >= 0, x+y+z <= 1."""

    ndims = 3
    name = "tetrahedron"
    volume = 1.0 / 6.0
    vtk_cell_type = 10  # VTK_TETRA

    @property
    def vertices(self) -> np.ndarray:
        return np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    @property
    def edge_refs(self) -> Tuple[Reference, ...]:
        tri = TriangleReference()
        return (tri, tri, tri, tri)

    @property
    def edge_transforms(self) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
        # Face 0: z=0, Face 1: y=0, Face 2: x=0, Face 3: x+y+z=1
        return (
            (np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), np.array([0.0, 0.0, 0.0])),
            (np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]), np.array([0.0, 0.0, 0.0])),
            (np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 0.0, 0.0])),
            (np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 0.0, 0.0])),
        )

    @property
    def edge_normals(self) -> Tuple[np.ndarray, ...]:
        s = 1.0 / np.sqrt(3.0)
        return (
            np.array([0.0, 0.0, -1.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([s, s, s]),
        )

    def getpoints(self, scheme: str, degree: int) -> Points:
        if scheme in ("gauss", "lobatto"):
            return gauss_tetrahedron(degree)
        if scheme == "uniform":
            return Points(simplex_equispaced_nodes(3, max(1, degree)), None)
        raise ValueError(f"Unknown quadrature scheme: {scheme!r}")

    def local_nodes(self, degree: int) -> np.ndarray:
        return simplex_equispaced_nodes(3, degree)

    def eval_basis(self, basis_type: str, degree: int, xi: np.ndarray, deriv: int = 0) -> np.ndarray:
        if basis_type in ("std", "lagrange", "discont"):
            return _simplex_lagrange(3, degree, xi, deriv=deriv)
        if basis_type == "bernstein":
            return _simplex_bernstein(3, degree, xi, deriv=deriv)
        raise ValueError(f"Unsupported basis_type={basis_type!r} for TetrahedronReference")


# Canonical singletons
POINT = PointReference()
LINE = LineReference()
SQUARE = HypercubeReference(2)
CUBE = HypercubeReference(3)
TRIANGLE = TriangleReference()
TETRAHEDRON = TetrahedronReference()
