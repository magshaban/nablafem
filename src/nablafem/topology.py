"""Finite element topologies: rectilinear, unstructured, boundary, and interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .element import (
    CUBE,
    LINE,
    POINT,
    SQUARE,
    TETRAHEDRON,
    TRIANGLE,
    Reference,
)
from .function import (
    BasisExpr,
    GeometryExpr,
    JacobianExpr,
    NormalExpr,
    TensorExpr,
    ensure_expr,
)
from .numeric import bspline_1d, equispaced_1d
from .sample import Integral, Sample
from .transform import (
    AffineTransform,
    ComposedTransform,
    IsoparametricTransform,
    Transform,
    metric_det,
    physical_normal,
)


class TopologyBasis(ABC):
    """Stores global DOF numbering and evaluates local shape functions per bulk element."""

    @property
    @abstractmethod
    def ndofs(self) -> int: ...

    @abstractmethod
    def eval_elem(self, elem_idx: int, xi: np.ndarray, deriv: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Return (dof_indices, values) on element `elem_idx`.

        values has shape (n_pts, len(dof_indices)) for deriv=0,
        or (n_pts, len(dof_indices), elem_ndims) for deriv=1.
        """


class ElementConnectivityBasis(TopologyBasis):
    """Lagrange, Bernstein, or discontinuous basis defined by per-element DOF tables."""

    def __init__(
        self,
        refs: Sequence[Reference],
        elem_dofs: Sequence[np.ndarray],
        ndofs: int,
        basis_type: str,
        degree: int,
    ) -> None:
        self._refs = list(refs)
        self._elem_dofs = [np.asarray(d, dtype=np.int64) for d in elem_dofs]
        self._ndofs = int(ndofs)
        self._basis_type = basis_type
        self._degree = int(degree)

    @property
    def ndofs(self) -> int:
        return self._ndofs

    def eval_elem(self, elem_idx: int, xi: np.ndarray, deriv: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        ref = self._refs[elem_idx]
        dofs = self._elem_dofs[elem_idx]
        vals = ref.eval_basis(self._basis_type, self._degree, xi, deriv=deriv)
        return dofs, vals


class RectilinearSplineBasis(TopologyBasis):
    """Tensor-product clamped B-spline basis on a RectilinearTopology (C^{continuity})."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        degree: int,
        continuity: int,
    ) -> None:
        self._shape = shape  # number of elements along each axis
        self._ndims = len(shape)
        self._degree = int(degree)
        self._continuity = int(continuity)
        if not (0 <= self._continuity < self._degree) and self._degree > 0:
            if self._continuity >= self._degree:
                raise ValueError(f"continuity ({continuity}) must be < degree ({degree})")
            if self._continuity < 0:
                raise ValueError(f"continuity must be >= 0, got {continuity}")

        self._knots: List[np.ndarray] = []
        self._n_basis_1d: List[int] = []
        self._mult = max(1, self._degree - self._continuity) if self._degree > 0 else 1

        for ne in shape:
            # Knots on [0, ne] matching element indices
            interior = []
            for k in range(1, ne):
                interior.extend([float(k)] * self._mult)
            kv = np.array(
                [0.0] * (self._degree + 1) + interior + [float(ne)] * (self._degree + 1),
                dtype=np.float64,
            )
            self._knots.append(kv)
            self._n_basis_1d.append(len(kv) - self._degree - 1)

        self._ndofs = int(np.prod(self._n_basis_1d))
        self._strides = [1] * self._ndims
        for d in range(self._ndims - 2, -1, -1):
            self._strides[d] = self._strides[d + 1] * self._n_basis_1d[d + 1]

    @property
    def ndofs(self) -> int:
        return self._ndofs

    def _elem_multi_index(self, elem_idx: int) -> Tuple[int, ...]:
        return tuple(int(i) for i in np.unravel_index(elem_idx, self._shape))

    def _active_1d(self, axis: int, elem_i: int) -> np.ndarray:
        # First active B-spline index in span [elem_i, elem_i + 1]
        start = elem_i * self._mult
        return np.arange(start, start + self._degree + 1, dtype=np.int64)

    def eval_elem(self, elem_idx: int, xi: np.ndarray, deriv: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        ei = self._elem_multi_index(elem_idx)
        n_pts = xi.shape[0]
        vals_1d: List[np.ndarray] = []
        ders_1d: List[np.ndarray] = []
        active_1d: List[np.ndarray] = []

        for d in range(self._ndims):
            # Map local xi[:, d] in [0, 1] to knot span [ei[d], ei[d] + 1]
            u = xi[:, d] + float(ei[d])
            act = self._active_1d(d, ei[d])
            active_1d.append(act)
            # Evaluate only on local trimmed knot window for speed
            kv = self._knots[d]
            B_full = bspline_1d(kv, self._degree, u, deriv=0)
            vals_1d.append(B_full[:, act])
            if deriv == 1:
                dB_full = bspline_1d(kv, self._degree, u, deriv=1)
                ders_1d.append(dB_full[:, act])

        # Global DOF indices via tensor product
        dofs = active_1d[0] * self._strides[0]
        for d in range(1, self._ndims):
            dofs = (dofs[:, None] + active_1d[d][None, :] * self._strides[d]).ravel()

        def _tp(factors: List[np.ndarray]) -> np.ndarray:
            out = factors[0]
            for f in factors[1:]:
                out = (out[:, :, None] * f[:, None, :]).reshape(n_pts, -1)
            return out

        if deriv == 0:
            return dofs, _tp(vals_1d)
        if deriv == 1:
            n_loc = len(dofs)
            grad = np.empty((n_pts, n_loc, self._ndims), dtype=np.float64)
            for d in range(self._ndims):
                factors = [ders_1d[k] if k == d else vals_1d[k] for k in range(self._ndims)]
                grad[:, :, d] = _tp(factors)
            return dofs, grad
        raise NotImplementedError("Only deriv=0 or 1 supported for B-spline basis")


class Topology(ABC):
    """Abstract finite element topology (bulk, boundary, or interface)."""

    @property
    @abstractmethod
    def ndims(self) -> int:
        """Intrinsic topological dimension of elements."""

    @property
    @abstractmethod
    def space_dims(self) -> int:
        """Ambient spatial dimension of the geometry."""

    @property
    @abstractmethod
    def nelems(self) -> int: ...

    @abstractmethod
    def element_ref(self, elem_idx: int) -> Reference: ...

    @abstractmethod
    def _eval_geom(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (x, jac, detJ, normal)."""

    @abstractmethod
    def _bulk_point_data(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple["Topology", int, np.ndarray, np.ndarray]:
        """Return (bulk_topology, bulk_elem_idx, xi_bulk, jac_bulk)."""

    def sample(self, scheme: str = "gauss", degree: int = 1) -> Sample:
        return Sample(self, scheme=scheme, degree=degree)

    def integral(self, expr: TensorExpr, degree: int, scheme: str = "gauss") -> Integral:
        """Create a lazy Integral of `expr` over this topology."""
        samp = self.sample(scheme=scheme, degree=degree)
        return Integral.single(samp, expr)

    def integrate(
        self,
        expr: TensorExpr,
        degree: int,
        scheme: str = "gauss",
        arguments: Optional[Dict[str, np.ndarray]] = None,
        **kw_arguments: np.ndarray,
    ) -> Any:
        """Immediately integrate `expr` over this topology."""
        return self.sample(scheme=scheme, degree=degree).integrate(expr, arguments=arguments, **kw_arguments)

    def integrate_w(
        self,
        expr: TensorExpr,
        degree: int,
        scheme: str = "gauss",
        arguments: Optional[Dict[str, np.ndarray]] = None,
        **kw_arguments: np.ndarray,
    ) -> Any:
        """Immediately integrate `expr * detJ` over this topology."""
        return self.sample(scheme=scheme, degree=degree).integrate_w(expr, arguments=arguments, **kw_arguments)

    def basis(self, basis_type: str = "std", degree: int = 1, continuity: Optional[int] = None) -> BasisExpr:
        raise NotImplementedError(f"basis() not supported on {self.__class__.__name__}")

    def __len__(self) -> int:
        return self.nelems

    def __getitem__(self, group: str) -> "Topology":
        raise KeyError(f"No group {group!r} on {self.__class__.__name__}")


@dataclass(frozen=True)
class FacetRecord:
    """One boundary or interface facet referencing its owner (and optional neighbor) element."""

    ref: Reference
    owner_elem: int
    owner_edge: int
    owner_transform: AffineTransform
    owner_ref_normal: np.ndarray
    neighbor_elem: Optional[int] = None
    neighbor_edge: Optional[int] = None
    neighbor_transform: Optional[AffineTransform] = None
    group: str = ""


class BoundaryTopology(Topology):
    """Codimension-1 topology over a collection of boundary or interface facets."""

    def __init__(
        self,
        parent: Topology,
        facets: Sequence[FacetRecord],
        groups: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        self._parent = parent
        self._facets = list(facets)
        self._groups: Dict[str, List[int]] = groups or {}
        if not groups:
            gmap: Dict[str, List[int]] = defaultdict(list)
            for i, f in enumerate(self._facets):
                if f.group:
                    gmap[f.group].append(i)
            self._groups = dict(gmap)

    @property
    def parent(self) -> Topology:
        return self._parent

    @property
    def ndims(self) -> int:
        return self._parent.ndims - 1

    @property
    def space_dims(self) -> int:
        return self._parent.space_dims

    @property
    def nelems(self) -> int:
        return len(self._facets)

    @property
    def groups(self) -> Tuple[str, ...]:
        return tuple(self._groups.keys())

    def element_ref(self, elem_idx: int) -> Reference:
        return self._facets[elem_idx].ref

    def _eval_geom(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        f = self._facets[elem_idx]
        if side == "minus" and f.neighbor_elem is not None and f.neighbor_transform is not None:
            xi_bulk = f.neighbor_transform.apply(xi)
            A = f.neighbor_transform.linear
            x, jac_bulk, _, _ = self._parent._eval_geom(f.neighbor_elem, xi_bulk)
        else:
            xi_bulk = f.owner_transform.apply(xi)
            A = f.owner_transform.linear
            x, jac_bulk, _, _ = self._parent._eval_geom(f.owner_elem, xi_bulk)
        # Facet Jacobian dx/deta = (dx/dxi) @ (dxi/deta)
        if self.ndims == 0:
            detJ = np.ones(xi.shape[0], dtype=np.float64)
            jac_facet = np.zeros((xi.shape[0], self.space_dims, 0), dtype=np.float64)
        else:
            jac_facet = np.einsum("pij,jk->pik", jac_bulk, A)
            detJ = metric_det(jac_facet)
        # Outward unit normal always oriented from owner ('plus') -> neighbor ('minus')
        if side == "minus":
            # Compute from owner side for consistent interface normal
            xi_own = f.owner_transform.apply(xi)
            _, jac_own, _, _ = self._parent._eval_geom(f.owner_elem, xi_own)
            normal = physical_normal(jac_own, f.owner_ref_normal)
        else:
            normal = physical_normal(jac_bulk, f.owner_ref_normal)
        return x, jac_facet, detJ, normal

    def _bulk_point_data(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[Topology, int, np.ndarray, np.ndarray]:
        f = self._facets[elem_idx]
        if side == "minus":
            if f.neighbor_elem is None or f.neighbor_transform is None:
                raise ValueError("Cannot evaluate 'minus' side on an exterior boundary facet")
            xi_bulk = f.neighbor_transform.apply(xi)
            _, jac_bulk, _, _ = self._parent._eval_geom(f.neighbor_elem, xi_bulk)
            return self._parent, f.neighbor_elem, xi_bulk, jac_bulk
        xi_bulk = f.owner_transform.apply(xi)
        _, jac_bulk, _, _ = self._parent._eval_geom(f.owner_elem, xi_bulk)
        return self._parent, f.owner_elem, xi_bulk, jac_bulk

    def __getitem__(self, selector: Union[str, Sequence[str]]) -> "BoundaryTopology":
        if isinstance(selector, str):
            names = [s.strip() for s in selector.split(",")]
        else:
            names = list(selector)
        indices: List[int] = []
        seen = set()
        for name in names:
            if name not in self._groups:
                raise KeyError(f"Unknown boundary group {name!r}; available: {sorted(self._groups.keys())}")
            for i in self._groups[name]:
                if i not in seen:
                    seen.add(i)
                    indices.append(i)
        sub_facets = [self._facets[i] for i in indices]
        return BoundaryTopology(self._parent, sub_facets)

    def __repr__(self) -> str:
        return f"BoundaryTopology(nelems={self.nelems}, ndims={self.ndims}, groups={list(self._groups.keys())})"


def _hypercube_ref(ndims: int) -> Reference:
    if ndims == 1:
        return LINE
    if ndims == 2:
        return SQUARE
    if ndims == 3:
        return CUBE
    raise ValueError(f"Unsupported rectilinear dimension: {ndims}")


class RectilinearTopology(Topology):
    """Structured Cartesian tensor-product topology on hypercubes (1D/2D/3D)."""

    def __init__(
        self,
        coords_1d: Sequence[np.ndarray],
        *,
        periodic: Sequence[int] = (),
    ) -> None:
        self._coords_1d = [np.asarray(c, dtype=np.float64) for c in coords_1d]
        for a, c in enumerate(self._coords_1d):
            if c.ndim != 1 or len(c) < 2 or not np.all(np.diff(c) > 0):
                raise ValueError(f"Axis {a} coordinates must be strictly increasing 1D array of length >= 2")
        self._ndims = len(self._coords_1d)
        self._shape = tuple(len(c) - 1 for c in self._coords_1d)
        self._nelems = int(np.prod(self._shape))
        self._ref = _hypercube_ref(self._ndims)
        self._periodic = tuple(sorted(set(periodic)))
        self._elem_strides = [1] * self._ndims
        for d in range(self._ndims - 2, -1, -1):
            self._elem_strides[d] = self._elem_strides[d + 1] * self._shape[d + 1]

        self._geom_expr = GeometryExpr(self._ndims)
        self._boundary_cache: Optional[BoundaryTopology] = None
        self._interface_cache: Optional[BoundaryTopology] = None

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndims(self) -> int:
        return self._ndims

    @property
    def space_dims(self) -> int:
        return self._ndims

    @property
    def nelems(self) -> int:
        return self._nelems

    @property
    def geometry(self) -> GeometryExpr:
        return self._geom_expr

    @property
    def coords_1d(self) -> Tuple[np.ndarray, ...]:
        return tuple(self._coords_1d)

    def element_ref(self, elem_idx: int) -> Reference:
        return self._ref

    def _elem_multi_index(self, elem_idx: int) -> Tuple[int, ...]:
        return tuple(int(i) for i in np.unravel_index(elem_idx, self._shape))

    def _elem_transform(self, elem_idx: int) -> AffineTransform:
        ei = self._elem_multi_index(elem_idx)
        lengths = np.array([self._coords_1d[d][ei[d] + 1] - self._coords_1d[d][ei[d]] for d in range(self._ndims)])
        offsets = np.array([self._coords_1d[d][ei[d]] for d in range(self._ndims)])
        return AffineTransform(np.diag(lengths), offsets)

    def _eval_geom(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        tr = self._elem_transform(elem_idx)
        x, jac = tr.eval(xi)
        detJ = np.full(xi.shape[0], float(np.prod(np.diag(tr.linear))), dtype=np.float64)
        return x, jac, detJ, None

    def _bulk_point_data(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[Topology, int, np.ndarray, np.ndarray]:
        tr = self._elem_transform(elem_idx)
        jac = tr.jacobian(xi)
        return self, elem_idx, xi, jac

    def basis(self, basis_type: str = "std", degree: int = 1, continuity: Optional[int] = None) -> BasisExpr:
        if basis_type in ("spline", "bspline"):
            if degree == 0:
                return self.basis("discont", degree=0)
            cont = degree - 1 if continuity is None else continuity
            bdata: TopologyBasis = RectilinearSplineBasis(self._shape, degree=degree, continuity=cont)
            return BasisExpr(bdata, name=f"spline_p{degree}_c{cont}")

        if basis_type == "discont":
            n_loc = self._ref.local_nodes(degree).shape[0]
            elem_dofs = [np.arange(e * n_loc, (e + 1) * n_loc, dtype=np.int64) for e in range(self._nelems)]
            bdata = ElementConnectivityBasis([self._ref] * self._nelems, elem_dofs, self._nelems * n_loc, "lagrange", degree)
            return BasisExpr(bdata, name=f"discont_p{degree}")

        if basis_type in ("std", "lagrange", "bernstein"):
            # Continuous structured tensor-product DOF numbering
            n_nodes_1d = [self._shape[d] * degree + 1 for d in range(self._ndims)]
            if self._periodic:
                n_nodes_1d = [
                    self._shape[d] * degree if d in self._periodic else n_nodes_1d[d]
                    for d in range(self._ndims)
                ]
            strides = [1] * self._ndims
            for d in range(self._ndims - 2, -1, -1):
                strides[d] = strides[d + 1] * n_nodes_1d[d + 1]
            ndofs = int(np.prod(n_nodes_1d))

            elem_dofs: List[np.ndarray] = []
            local_offsets = [np.arange(degree + 1, dtype=np.int64) for _ in range(self._ndims)]
            grids = np.meshgrid(*local_offsets, indexing="ij")
            loc_multi = np.stack([g.ravel() for g in grids], axis=-1)

            for e in range(self._nelems):
                ei = self._elem_multi_index(e)
                global_idx = np.zeros(loc_multi.shape[0], dtype=np.int64)
                for d in range(self._ndims):
                    idx_d = ei[d] * degree + loc_multi[:, d]
                    if d in self._periodic:
                        idx_d = idx_d % n_nodes_1d[d]
                    global_idx += idx_d * strides[d]
                elem_dofs.append(global_idx)

            bdata = ElementConnectivityBasis(
                [self._ref] * self._nelems, elem_dofs, ndofs, basis_type, degree
            )
            return BasisExpr(bdata, name=f"{basis_type}_p{degree}")

        raise ValueError(f"Unknown basis_type: {basis_type!r}")

    @property
    def boundary(self) -> BoundaryTopology:
        if self._boundary_cache is not None:
            return self._boundary_cache
        axis_names = [("left", "right"), ("bottom", "top"), ("back", "front")]
        facets: List[FacetRecord] = []
        edge_refs = self._ref.edge_refs
        edge_trs = self._ref.edge_transforms
        edge_nrms = self._ref.edge_normals

        for d in range(self._ndims):
            if d in self._periodic:
                continue
            for side in (0, 1):
                edge_id = 2 * d + side
                A, b = edge_trs[edge_id]
                aff = AffineTransform(A, b)
                group = axis_names[d][side]
                target = 0 if side == 0 else self._shape[d] - 1
                for e in range(self._nelems):
                    ei = self._elem_multi_index(e)
                    if ei[d] == target:
                        facets.append(
                            FacetRecord(
                                ref=edge_refs[edge_id],
                                owner_elem=e,
                                owner_edge=edge_id,
                                owner_transform=aff,
                                owner_ref_normal=edge_nrms[edge_id],
                                group=group,
                            )
                        )
        self._boundary_cache = BoundaryTopology(self, facets)
        return self._boundary_cache

    @property
    def interfaces(self) -> BoundaryTopology:
        if self._interface_cache is not None:
            return self._interface_cache
        facets: List[FacetRecord] = []
        edge_refs = self._ref.edge_refs
        edge_trs = self._ref.edge_transforms
        edge_nrms = self._ref.edge_normals

        for d in range(self._ndims):
            edge_plus = 2 * d + 1
            edge_minus = 2 * d
            A_p, b_p = edge_trs[edge_plus]
            A_m, b_m = edge_trs[edge_minus]
            aff_p = AffineTransform(A_p, b_p)
            aff_m = AffineTransform(A_m, b_m)
            for e in range(self._nelems):
                ei = self._elem_multi_index(e)
                if ei[d] + 1 < self._shape[d]:
                    nb_ei = list(ei)
                    nb_ei[d] += 1
                    nb_e = int(np.ravel_multi_index(nb_ei, self._shape))
                    facets.append(
                        FacetRecord(
                            ref=edge_refs[edge_plus],
                            owner_elem=e,
                            owner_edge=edge_plus,
                            owner_transform=aff_p,
                            owner_ref_normal=edge_nrms[edge_plus],
                            neighbor_elem=nb_e,
                            neighbor_edge=edge_minus,
                            neighbor_transform=aff_m,
                            group="internal",
                        )
                    )
        self._interface_cache = BoundaryTopology(self, facets)
        return self._interface_cache

    def refine(self, factor: int = 2) -> "RectilinearTopology":
        """Uniformly refine each cell into `factor` sub-intervals per axis."""
        if factor < 2:
            raise ValueError("refine factor must be >= 2")
        new_coords = []
        for c in self._coords_1d:
            parts = [np.linspace(c[i], c[i + 1], factor + 1)[:-1] for i in range(len(c) - 1)]
            parts.append(np.array([c[-1]]))
            new_coords.append(np.concatenate(parts))
        return RectilinearTopology(new_coords, periodic=self._periodic)

    def vertices_and_cells(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Return (node_coords, connectivity, vtk_cell_type) for linear VTU export."""
        grids = np.meshgrid(*self._coords_1d, indexing="ij")
        pts = np.stack([g.ravel() for g in grids], axis=-1)
        node_shape = tuple(len(c) for c in self._coords_1d)
        cells = []
        ref_verts = self._ref.vertices.astype(np.int64)
        for e in range(self._nelems):
            ei = np.array(self._elem_multi_index(e), dtype=np.int64)
            v_multi = ei[None, :] + ref_verts
            v_idx = np.ravel_multi_index(v_multi.T, node_shape)
            cells.append(v_idx)
        return pts, np.array(cells, dtype=np.int64), self._ref.vtk_cell_type

    def __repr__(self) -> str:
        return f"RectilinearTopology(shape={self._shape}, nelems={self._nelems})"


def _match_facet_transform(
    ref_owner: Reference,
    owner_edge: int,
    ref_neighbor: Reference,
    neighbor_edge: int,
    owner_nodes: np.ndarray,
    neighbor_nodes: np.ndarray,
) -> AffineTransform:
    """Compute affine map on neighbor facet matching owner facet vertex ordering."""
    f_ref = ref_owner.edge_refs[owner_edge]
    A_n, b_n = ref_neighbor.edge_transforms[neighbor_edge]
    aff_n = AffineTransform(A_n, b_n)
    if f_ref.ndims == 0:
        return aff_n

    # Map facet vertices to physical coordinates on both sides
    f_verts = f_ref.vertices
    A_o, b_o = ref_owner.edge_transforms[owner_edge]
    aff_o = AffineTransform(A_o, b_o)
    xi_o = aff_o.apply(f_verts)
    xi_n = aff_n.apply(f_verts)
    x_o = ref_owner.eval_basis("std", 1, xi_o) @ owner_nodes
    x_n = ref_neighbor.eval_basis("std", 1, xi_n) @ neighbor_nodes

    # Match each owner facet vertex to the closest neighbor facet vertex
    perm = []
    for xo in x_o:
        dists = np.linalg.norm(x_n - xo[None, :], axis=1)
        perm.append(int(np.argmin(dists)))

    # Fit affine map eta_n = M @ eta_o + t on reference facet vertices
    n_v = f_verts.shape[0]
    eta_target = f_verts[perm]
    # Solve [f_verts, 1] @ [M^T; t^T] = eta_target
    design = np.hstack([f_verts, np.ones((n_v, 1))])
    coeffs, *_ = np.linalg.lstsq(design, eta_target, rcond=None)
    M = coeffs[:-1, :].T
    t = coeffs[-1, :]
    return aff_n.compose(AffineTransform(M, t))


class UnstructuredTopology(Topology):
    """Unstructured finite element mesh topology supporting mixed elements and curved orders."""

    def __init__(
        self,
        coords: np.ndarray,
        elem_refs: Sequence[Reference],
        elem_nodes: Sequence[np.ndarray],
        *,
        geom_degree: int = 1,
        boundary_groups: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        elem_groups: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        self._coords = np.asarray(coords, dtype=np.float64)
        if self._coords.ndim != 2:
            raise ValueError(f"coords must be 2D (n_nodes, space_dims), got {self._coords.shape}")
        self._elem_refs = list(elem_refs)
        self._elem_nodes = [np.asarray(n, dtype=np.int64) for n in elem_nodes]
        if len(self._elem_refs) != len(self._elem_nodes):
            raise ValueError("elem_refs and elem_nodes must have the same length")
        self._nelems = len(self._elem_refs)
        self._ndims = self._elem_refs[0].ndims if self._nelems else 0
        self._space_dims = self._coords.shape[1]
        self._geom_degree = int(geom_degree)
        self._geom_expr = GeometryExpr(self._space_dims)
        self._explicit_bdy_groups = boundary_groups or {}
        self._elem_groups = elem_groups or {}
        self._transforms: List[Transform] = [
            IsoparametricTransform(ref, self._geom_degree, self._coords[nodes])
            for ref, nodes in zip(self._elem_refs, self._elem_nodes)
        ]
        self._boundary_cache: Optional[BoundaryTopology] = None
        self._interface_cache: Optional[BoundaryTopology] = None

    @property
    def coords(self) -> np.ndarray:
        return self._coords

    @property
    def elem_nodes(self) -> List[np.ndarray]:
        return self._elem_nodes

    @property
    def elem_groups(self) -> Dict[str, List[int]]:
        return self._elem_groups

    @property
    def ndims(self) -> int:
        return self._ndims

    @property
    def space_dims(self) -> int:
        return self._space_dims

    @property
    def nelems(self) -> int:
        return self._nelems

    @property
    def geometry(self) -> GeometryExpr:
        return self._geom_expr

    def element_ref(self, elem_idx: int) -> Reference:
        return self._elem_refs[elem_idx]

    def _eval_geom(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        x, jac = self._transforms[elem_idx].eval(xi)
        detJ = metric_det(jac)
        return x, jac, detJ, None

    def _bulk_point_data(self, elem_idx: int, xi: np.ndarray, side: str = "plus") -> Tuple[Topology, int, np.ndarray, np.ndarray]:
        jac = self._transforms[elem_idx].jacobian(xi)
        return self, elem_idx, xi, jac

    def basis(self, basis_type: str = "std", degree: int = 1, continuity: Optional[int] = None) -> BasisExpr:
        if basis_type == "discont":
            elem_dofs: List[np.ndarray] = []
            offset = 0
            for ref in self._elem_refs:
                n_loc = ref.local_nodes(degree).shape[0]
                elem_dofs.append(np.arange(offset, offset + n_loc, dtype=np.int64))
                offset += n_loc
            bdata: TopologyBasis = ElementConnectivityBasis(self._elem_refs, elem_dofs, offset, "lagrange", degree)
            return BasisExpr(bdata, name=f"discont_p{degree}")

        if basis_type in ("std", "lagrange", "bernstein"):
            # Fast path if degree matches geom_degree and connectivity is shared
            if degree == self._geom_degree and basis_type in ("std", "lagrange"):
                # Re-index used nodes densely
                used = np.unique(np.concatenate(self._elem_nodes)) if self._nelems else np.empty(0, dtype=np.int64)
                remap = {int(old): new for new, old in enumerate(used)}
                elem_dofs = [np.array([remap[int(i)] for i in en], dtype=np.int64) for en in self._elem_nodes]
                bdata = ElementConnectivityBasis(self._elem_refs, elem_dofs, len(used), basis_type, degree)
                return BasisExpr(bdata, name=f"{basis_type}_p{degree}")

            # General geometric node deduplication for arbitrary degree p!
            # Scale rounding tolerance relative to mesh bounding box
            bbox = np.ptp(self._coords, axis=0)
            scale = float(np.max(bbox)) if bbox.size and np.max(bbox) > 0 else 1.0
            tol_dec = 9
            node_map: Dict[Tuple[int, ...], int] = {}
            elem_dofs = []
            next_id = 0
            for e, ref in enumerate(self._elem_refs):
                loc_xi = ref.local_nodes(degree)
                phys = self._transforms[e].apply(loc_xi)
                dofs = np.empty(len(phys), dtype=np.int64)
                for j, pt in enumerate(phys):
                    key = tuple(int(round(val / scale * (10 ** tol_dec))) for val in pt)
                    gid = node_map.get(key)
                    if gid is None:
                        gid = next_id
                        node_map[key] = gid
                        next_id += 1
                    dofs[j] = gid
                elem_dofs.append(dofs)
            bdata = ElementConnectivityBasis(self._elem_refs, elem_dofs, next_id, basis_type, degree)
            return BasisExpr(bdata, name=f"{basis_type}_p{degree}")

        raise ValueError(f"Unsupported basis_type={basis_type!r} on UnstructuredTopology")

    def _facet_vertex_key(self, elem_idx: int, edge_idx: int) -> Tuple[int, ...]:
        ref = self._elem_refs[elem_idx]
        f_ref = ref.edge_refs[edge_idx]
        A, b = ref.edge_transforms[edge_idx]
        aff = AffineTransform(A, b)
        xi_v = aff.apply(f_ref.vertices)
        # Match to linear corner vertex indices
        lin_nodes = ref.local_nodes(1)
        en = self._elem_nodes[elem_idx]
        v_ids = []
        for xv in xi_v:
            dists = np.linalg.norm(lin_nodes - xv[None, :], axis=1)
            local_i = int(np.argmin(dists))
            v_ids.append(int(en[local_i]))
        return tuple(sorted(v_ids))

    def _build_facets(self) -> Tuple[BoundaryTopology, BoundaryTopology]:
        facet_map: Dict[Tuple[int, ...], List[Tuple[int, int]]] = defaultdict(list)
        for e, ref in enumerate(self._elem_refs):
            for ed in range(len(ref.edge_refs)):
                key = self._facet_vertex_key(e, ed)
                facet_map[key].append((e, ed))

        # Reverse lookup from explicit boundary groups (e.g. Gmsh physical curves/surfaces)
        explicit_map: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        for gname, pairs in self._explicit_bdy_groups.items():
            for pair in pairs:
                explicit_map[pair].append(gname)

        bdy_facets: List[FacetRecord] = []
        bdy_groups: Dict[str, List[int]] = defaultdict(list)
        int_facets: List[FacetRecord] = []

        for key, owners in facet_map.items():
            if len(owners) == 1:
                e, ed = owners[0]
                ref = self._elem_refs[e]
                A, b = ref.edge_transforms[ed]
                idx = len(bdy_facets)
                gnames = explicit_map.get((e, ed), [])
                primary_group = gnames[0] if gnames else "boundary"
                bdy_facets.append(
                    FacetRecord(
                        ref=ref.edge_refs[ed],
                        owner_elem=e,
                        owner_edge=ed,
                        owner_transform=AffineTransform(A, b),
                        owner_ref_normal=ref.edge_normals[ed],
                        group=primary_group,
                    )
                )
                bdy_groups["boundary"].append(idx)
                for gn in gnames:
                    bdy_groups[gn].append(idx)
            elif len(owners) == 2:
                (e1, ed1), (e2, ed2) = owners
                r1, r2 = self._elem_refs[e1], self._elem_refs[e2]
                A1, b1 = r1.edge_transforms[ed1]
                n1 = r1.local_nodes(1)
                n2 = r2.local_nodes(1)
                coords1 = self._transforms[e1].apply(n1)
                coords2 = self._transforms[e2].apply(n2)
                aff2 = _match_facet_transform(r1, ed1, r2, ed2, coords1, coords2)
                int_facets.append(
                    FacetRecord(
                        ref=r1.edge_refs[ed1],
                        owner_elem=e1,
                        owner_edge=ed1,
                        owner_transform=AffineTransform(A1, b1),
                        owner_ref_normal=r1.edge_normals[ed1],
                        neighbor_elem=e2,
                        neighbor_edge=ed2,
                        neighbor_transform=aff2,
                        group="internal",
                    )
                )

        bdy = BoundaryTopology(self, bdy_facets, groups=dict(bdy_groups))
        inter = BoundaryTopology(self, int_facets, groups={"internal": list(range(len(int_facets)))})
        return bdy, inter

    @property
    def boundary(self) -> BoundaryTopology:
        if self._boundary_cache is None or self._interface_cache is None:
            self._boundary_cache, self._interface_cache = self._build_facets()
        return self._boundary_cache

    @property
    def interfaces(self) -> BoundaryTopology:
        if self._boundary_cache is None or self._interface_cache is None:
            self._boundary_cache, self._interface_cache = self._build_facets()
        return self._interface_cache

    def vertices_and_cells(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Return (node_coords, corner_cells, vtk_cell_types) for VTU export."""
        types = [r.vtk_cell_type for r in self._elem_refs]
        # Extract corner vertex indices matching ref.vertices
        cells: List[np.ndarray] = []
        for e, ref in enumerate(self._elem_refs):
            lin = ref.local_nodes(1)
            en = self._elem_nodes[e]
            v_idx = []
            for v in ref.vertices:
                dists = np.linalg.norm(lin - v[None, :], axis=1)
                v_idx.append(int(en[int(np.argmin(dists))]))
            cells.append(np.array(v_idx, dtype=np.int64))
        return self._coords, np.array(cells, dtype=object) if len({len(c) for c in cells}) > 1 else np.array(cells, dtype=np.int64), types

    def __repr__(self) -> str:
        return f"UnstructuredTopology(nelems={self._nelems}, ndims={self._ndims}, geom_degree={self._geom_degree})"
