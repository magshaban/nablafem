"""Lazy symbolic tensor expression graph with automatic differentiation and sparse DOF tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .numeric import kronecker_delta, levi_civita
from .transform import grad_to_physical, metric_det, physical_normal

Shape = Tuple[int, ...]
DofIndex = Optional[np.ndarray]  # None for dense axis, 1D int64 array for sparse DOF axis


@dataclass
class LocalArray:
    """Element-local evaluated array with optional axis-wise sparse DOF index maps.

    Attributes
    ----------
    values : np.ndarray
        Evaluated values with shape (n_pts, *local_shape).
    dof_indices : tuple[DofIndex, ...]
        One entry per tensor axis (excluding leading point axis 0).
        If entry k is None, axis k is dense with size logical_shape[k].
        If entry k is a 1D int64 array of global DOF indices, axis k is sparse
        and values.shape[k + 1] == len(dof_indices[k]).
    """

    values: np.ndarray
    dof_indices: Tuple[DofIndex, ...]

    @property
    def npoints(self) -> int:
        return self.values.shape[0]

    @property
    def ndim(self) -> int:
        return len(self.dof_indices)

    def is_dense(self) -> bool:
        return all(d is None for d in self.dof_indices)

    def to_dense(self, logical_shape: Shape) -> np.ndarray:
        """Materialize as a dense array of shape (n_pts, *logical_shape)."""
        if self.is_dense():
            return self.values
        out_shape = (self.npoints,) + logical_shape
        out = np.zeros(out_shape, dtype=self.values.dtype)
        idx: list[Any] = [slice(None)]
        for d in self.dof_indices:
            idx.append(slice(None) if d is None else d)
        # Handle multiple sparse axes via np.ix_
        sparse_axes = [k for k, d in enumerate(self.dof_indices) if d is not None]
        if len(sparse_axes) == 1:
            out[tuple(idx)] = self.values
        else:
            # Build open mesh indices
            grid: list[Any] = [slice(None)]
            mesh_src = [self.dof_indices[k] for k in sparse_axes]
            mesh = np.ix_(*mesh_src)
            m_ptr = 0
            for k, d in enumerate(self.dof_indices):
                if d is None:
                    grid.append(slice(None))
                else:
                    # Insert broadcasting slices for non-sparse axes
                    grid.append(mesh[m_ptr])
                    m_ptr += 1
            # For mixed dense + multiple sparse axes, use fancy indexing carefully
            if len(sparse_axes) == self.ndim:
                out[tuple(grid)] = self.values
            else:
                # Reorder so sparse axes are last, fill, then transpose back
                dense_axes = [k for k, d in enumerate(self.dof_indices) if d is None]
                perm = [0] + [k + 1 for k in dense_axes] + [k + 1 for k in sparse_axes]
                inv_perm = np.argsort(perm)
                tmp = np.zeros(
                    (self.npoints,)
                    + tuple(logical_shape[k] for k in dense_axes)
                    + tuple(logical_shape[k] for k in sparse_axes),
                    dtype=self.values.dtype,
                )
                vals_t = np.transpose(self.values, perm)
                s_idx = (slice(None),) + (slice(None),) * len(dense_axes) + mesh
                tmp[s_idx] = vals_t
                out = np.transpose(tmp, inv_perm)
        return out


def _align_sparse_axis(
    a_vals: np.ndarray,
    a_dof: DofIndex,
    b_vals: np.ndarray,
    b_dof: DofIndex,
    axis: int,
) -> Tuple[np.ndarray, np.ndarray, DofIndex]:
    """Align two arrays along tensor axis `axis` (array axis `axis + 1`)."""
    if a_dof is None and b_dof is None:
        return a_vals, b_vals, None
    if a_dof is None:
        # Broadcast dense length-1 axis to b_dof
        return a_vals, b_vals, b_dof
    if b_dof is None:
        return a_vals, b_vals, a_dof
    if a_dof.shape == b_dof.shape and np.array_equal(a_dof, b_dof):
        return a_vals, b_vals, a_dof
    # Union of indices
    union = np.union1d(a_dof, b_dof)
    pos_a = np.searchsorted(union, a_dof)
    pos_b = np.searchsorted(union, b_dof)
    arr_ax = axis + 1

    new_a_shape = list(a_vals.shape)
    new_a_shape[arr_ax] = len(union)
    new_a = np.zeros(new_a_shape, dtype=a_vals.dtype)
    sl_a = [slice(None)] * a_vals.ndim
    sl_a[arr_ax] = pos_a
    new_a[tuple(sl_a)] = a_vals

    new_b_shape = list(b_vals.shape)
    new_b_shape[arr_ax] = len(union)
    new_b = np.zeros(new_b_shape, dtype=b_vals.dtype)
    sl_b = [slice(None)] * b_vals.ndim
    sl_b[arr_ax] = pos_b
    new_b[tuple(sl_b)] = b_vals

    return new_a, new_b, union


def _align_pair_for_broadcast(a: LocalArray, b: LocalArray) -> Tuple[np.ndarray, np.ndarray, Tuple[DofIndex, ...]]:
    """Broadcast-align two LocalArrays so elementwise numpy ops work directly."""
    ndim = max(a.ndim, b.ndim)
    a_dofs = (None,) * (ndim - a.ndim) + a.dof_indices
    b_dofs = (None,) * (ndim - b.ndim) + b.dof_indices
    a_vals = a.values.reshape((a.npoints,) + (1,) * (ndim - a.ndim) + a.values.shape[1:])
    b_vals = b.values.reshape((b.npoints,) + (1,) * (ndim - b.ndim) + b.values.shape[1:])
    out_dofs: list[DofIndex] = []
    for k in range(ndim):
        a_vals, b_vals, d = _align_sparse_axis(a_vals, a_dofs[k], b_vals, b_dofs[k], k)
        out_dofs.append(d)
    return a_vals, b_vals, tuple(out_dofs)


def _zeros_like_shape(n_pts: int, shape: Shape, dtype: Any = np.float64) -> LocalArray:
    """Create a zero LocalArray, keeping sparse axes empty (size 0) for speed."""
    # Use dense zeros when small, empty sparse array when large?
    # Actually keeping empty sparse axes is tricky if combined with non-zero; use dense only for small shapes.
    return LocalArray(
        np.zeros((n_pts,) + shape, dtype=dtype),
        (None,) * len(shape),
    )


def _zeros_sparse(n_pts: int, shape: Shape, dtype: Any = np.float64) -> LocalArray:
    """Zero LocalArray with zero-length sparse axes so adding with any sparse tensor is O(1)."""
    return LocalArray(
        np.zeros((n_pts,) + (0,) * len(shape), dtype=dtype),
        tuple(np.empty(0, dtype=np.int64) for _ in shape),
    )


class EvalContext:
    """Evaluation context for a single element (or interface facet) at reference points xi."""

    def __init__(
        self,
        topology: Any,
        elem_idx: int,
        xi: np.ndarray,
        arguments: Optional[Mapping[str, np.ndarray]] = None,
        side: str = "plus",
        grad_cache: Optional[Dict[Any, Any]] = None,
    ) -> None:
        self.topology = topology
        self.elem_idx = int(elem_idx)
        self.xi = np.asarray(xi, dtype=np.float64)
        self.arguments: Dict[str, np.ndarray] = (
            {k: np.asarray(v, dtype=np.float64) for k, v in arguments.items()}
            if arguments is not None
            else {}
        )
        self.side = side
        self._cache: Dict[Any, Any] = {} if grad_cache is None else grad_cache

    @property
    def npoints(self) -> int:
        return self.xi.shape[0]

    def with_side(self, side: str) -> "EvalContext":
        if side == self.side:
            return self
        return EvalContext(self.topology, self.elem_idx, self.xi, self.arguments, side=side)

    def geom_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (x, jac, detJ, normal) for the current element/facet and side."""
        key = ("geom", self.side)
        if key not in self._cache:
            self._cache[key] = self.topology._eval_geom(self.elem_idx, self.xi, side=self.side)
        return self._cache[key]

    def bulk_eval(self) -> Tuple[Any, int, np.ndarray, np.ndarray]:
        """Return (bulk_topology, bulk_elem_idx, xi_bulk, jac_bulk) for basis evaluation."""
        key = ("bulk", self.side)
        if key not in self._cache:
            self._cache[key] = self.topology._bulk_point_data(self.elem_idx, self.xi, side=self.side)
        return self._cache[key]


def _empty_like_array(arr: LocalArray) -> bool:
    return any(d is not None and len(d) == 0 for d in arr.dof_indices)


class TensorExpr(ABC):
    """Base class for lazy symbolic tensor expressions."""

    @property
    @abstractmethod
    def shape(self) -> Shape: ...

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        s = 1
        for d in self.shape:
            s *= d
        return s

    @abstractmethod
    def eval_local(self, ctx: EvalContext) -> LocalArray:
        """Evaluate on element context returning a LocalArray."""

    def eval_dense(self, ctx: EvalContext) -> np.ndarray:
        """Evaluate on element context as dense (n_pts, *shape) array."""
        return self.eval_local(ctx).to_dense(self.shape)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        """Evaluate spatial gradient d(expr)/dx with shape (n_pts, *shape, space_dims)."""
        raise TypeError(f"Spatial gradient not implemented for {self.__class__.__name__}")

    def _derivative(self, arg: "Argument") -> "TensorExpr":
        return Zeros(self.shape + arg.shape)

    def derivative(self, arg: Union[str, "Argument"], shape: Optional[Shape] = None) -> "TensorExpr":
        """Symbolically differentiate this expression w.r.t. an Argument."""
        if isinstance(arg, str):
            arg_obj = self._find_argument(arg)
            if arg_obj is None:
                if shape is None:
                    return Zeros(self.shape + (0,))
                arg_obj = Argument(arg, shape)
            arg = arg_obj
        return self._derivative(arg)

    def _find_argument(self, name: str) -> Optional["Argument"]:
        for child in self._children():
            found = child._find_argument(name)
            if found is not None:
                return found
        return None

    def _children(self) -> Tuple["TensorExpr", ...]:
        return ()

    def arguments_used(self) -> Dict[str, "Argument"]:
        out: Dict[str, Argument] = {}
        self._collect_arguments(out)
        return out

    def _collect_arguments(self, out: Dict[str, "Argument"]) -> None:
        for child in self._children():
            child._collect_arguments(out)

    def is_zero(self) -> bool:
        return isinstance(self, Zeros)

    def replace_argument(self, name: str, value: "TensorExpr") -> "TensorExpr":
        return self._replace(lambda node: value if isinstance(node, Argument) and node.name == name else None)

    def _replace(self, fn: Callable[["TensorExpr"], Optional["TensorExpr"]]) -> "TensorExpr":
        hit = fn(self)
        if hit is not None:
            return hit
        return self

    def __call__(self, **kwargs: Any) -> "TensorExpr":
        """Substitute arguments with arrays or expressions (not mutating self)."""
        res: TensorExpr = self
        for k, v in kwargs.items():
            expr_v = ensure_expr(v)
            res = res.replace_argument(k, expr_v)
        return res

    # Arithmetic operators
    def __neg__(self) -> "TensorExpr":
        if self.is_zero():
            return self
        return Neg(self)

    def __add__(self, other: Any) -> "TensorExpr":
        o = ensure_expr(other)
        if self.is_zero():
            return _broadcast_to_shape(o, _broadcast_shape(self.shape, o.shape))
        if o.is_zero():
            return _broadcast_to_shape(self, _broadcast_shape(self.shape, o.shape))
        return Add(self, o)

    def __radd__(self, other: Any) -> "TensorExpr":
        return ensure_expr(other).__add__(self)

    def __sub__(self, other: Any) -> "TensorExpr":
        o = ensure_expr(other)
        if o.is_zero():
            return _broadcast_to_shape(self, _broadcast_shape(self.shape, o.shape))
        if self.is_zero():
            return _broadcast_to_shape(-o, _broadcast_shape(self.shape, o.shape))
        return Sub(self, o)

    def __rsub__(self, other: Any) -> "TensorExpr":
        return ensure_expr(other).__sub__(self)

    def __mul__(self, other: Any) -> "TensorExpr":
        o = ensure_expr(other)
        if self.is_zero() or o.is_zero():
            return Zeros(_broadcast_shape(self.shape, o.shape))
        if isinstance(o, Constant) and o.shape == () and float(o.value) == 1.0:
            return self
        if isinstance(self, Constant) and self.shape == () and float(self.value) == 1.0:
            return o
        return Mul(self, o)

    def __rmul__(self, other: Any) -> "TensorExpr":
        return ensure_expr(other).__mul__(self)

    def __truediv__(self, other: Any) -> "TensorExpr":
        o = ensure_expr(other)
        if self.is_zero():
            return Zeros(_broadcast_shape(self.shape, o.shape))
        if isinstance(o, Constant) and o.shape == () and float(o.value) == 1.0:
            return self
        return Div(self, o)

    def __rtruediv__(self, other: Any) -> "TensorExpr":
        return ensure_expr(other).__truediv__(self)

    def __pow__(self, other: Any) -> "TensorExpr":
        return Pow(self, ensure_expr(other))

    def __matmul__(self, other: Any) -> "TensorExpr":
        return matmul(self, ensure_expr(other))

    def __getitem__(self, item: Any) -> "TensorExpr":
        return Take(self, item)

    @property
    def T(self) -> "TensorExpr":
        return transpose(self)

    def dot(self, other: Any) -> "TensorExpr":
        """Contract the first axis of self (or last) with an argument or expression."""
        if isinstance(other, str):
            if self.ndim == 0:
                raise ValueError("Cannot dot scalar with named argument")
            arg = Argument(other, (self.shape[0],))
            return dotarg(self, arg)
        o = ensure_expr(other)
        if isinstance(o, Argument) and self.ndim >= 1 and o.ndim == 1 and self.shape[0] == o.shape[0]:
            return dotarg(self, o)
        return dot(self, o)

    def grad(self, geom: "TensorExpr") -> "TensorExpr":
        return grad(self, geom)

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> "TensorExpr":
        return reduce_sum(self, axis=axis)

    def transpose(self, axes: Optional[Sequence[int]] = None) -> "TensorExpr":
        return transpose(self, axes=axes)

    def vector(self, dim: int) -> "TensorExpr":
        """Lift a scalar basis expression of shape (N,) into a vector basis of shape (N*dim, dim)."""
        if isinstance(self, BasisExpr):
            return self.vector(dim)
        raise TypeError("vector() is supported on BasisExpr")


def _broadcast_shape(s1: Shape, s2: Shape) -> Shape:
    try:
        return np.broadcast_shapes(s1, s2)
    except ValueError as exc:
        raise ValueError(f"Cannot broadcast shapes {s1} and {s2}") from exc


def _broadcast_to_shape(expr: TensorExpr, shape: Shape) -> TensorExpr:
    if expr.shape == shape:
        return expr
    if expr.is_zero():
        return Zeros(shape)
    return Broadcast(expr, shape)


def ensure_expr(value: Any) -> TensorExpr:
    if isinstance(value, TensorExpr):
        return value
    return Constant(value)


class Zeros(TensorExpr):
    """Exact symbolic zero tensor (used to short-circuit derivatives and sparse assembly)."""

    def __init__(self, shape: Shape) -> None:
        self._shape = tuple(int(s) for s in shape)

    @property
    def shape(self) -> Shape:
        return self._shape

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        return _zeros_sparse(ctx.npoints, self._shape)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        _, jac, _, _ = ctx.geom_data()
        return _zeros_sparse(ctx.npoints, self._shape + (jac.shape[1],))

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return Zeros(self._shape + arg.shape)

    def __repr__(self) -> str:
        return f"Zeros({self._shape})"


class Constant(TensorExpr):
    """Spatially constant array expression."""

    def __init__(self, value: Any) -> None:
        arr = np.asarray(value, dtype=np.float64)
        arr.setflags(write=False)
        self.value = arr

    @property
    def shape(self) -> Shape:
        return self.value.shape

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        n = ctx.npoints
        vals = np.broadcast_to(self.value[None, ...], (n,) + self.shape).copy()
        return LocalArray(vals, (None,) * self.ndim)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        _, jac, _, _ = ctx.geom_data()
        return _zeros_sparse(ctx.npoints, self.shape + (jac.shape[1],))

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return Zeros(self.shape + arg.shape)

    def __repr__(self) -> str:
        if self.shape == ():
            return f"Constant({float(self.value):g})"
        return f"Constant(shape={self.shape})"


class Argument(TensorExpr):
    """Named DOF vector/tensor argument (unknown field coefficients)."""

    def __init__(self, name: str, shape: Shape) -> None:
        self.name = str(name)
        self._shape = tuple(int(s) for s in shape)

    @property
    def shape(self) -> Shape:
        return self._shape

    def _find_argument(self, name: str) -> Optional["Argument"]:
        return self if self.name == name else None

    def _collect_arguments(self, out: Dict[str, "Argument"]) -> None:
        if self.name not in out:
            out[self.name] = self

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        if self.name not in ctx.arguments:
            raise KeyError(f"Missing argument value for {self.name!r}")
        val = np.asarray(ctx.arguments[self.name], dtype=np.float64)
        if val.shape != self._shape:
            raise ValueError(f"Argument {self.name!r} expected shape {self._shape}, got {val.shape}")
        vals = np.broadcast_to(val[None, ...], (ctx.npoints,) + self._shape).copy()
        return LocalArray(vals, (None,) * self.ndim)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        _, jac, _, _ = ctx.geom_data()
        return _zeros_sparse(ctx.npoints, self._shape + (jac.shape[1],))

    def _derivative(self, arg: "Argument") -> TensorExpr:
        if arg.name == self.name:
            if self.ndim == 1:
                return SparseIdentity(self._shape[0])
            return Constant(np.eye(self.size).reshape(self._shape + arg.shape))
        return Zeros(self._shape + arg.shape)

    def __repr__(self) -> str:
        return f"Argument({self.name!r}, shape={self._shape})"


class SparseIdentity(TensorExpr):
    """Identity tensor on a DOF axis (only materialized when needed)."""

    def __init__(self, n: int) -> None:
        self.n = int(n)

    @property
    def shape(self) -> Shape:
        return (self.n, self.n)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        idx = np.arange(self.n, dtype=np.int64)
        eye = np.broadcast_to(np.eye(self.n, dtype=np.float64)[None, :, :], (ctx.npoints, self.n, self.n)).copy()
        return LocalArray(eye, (idx, idx))


class GeometryExpr(TensorExpr):
    """Physical spatial coordinate vector x."""

    def __init__(self, space_dims: int) -> None:
        self._space_dims = int(space_dims)

    @property
    def shape(self) -> Shape:
        return (self._space_dims,)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        x, _, _, _ = ctx.geom_data()
        return LocalArray(x, (None,))

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        d = self._space_dims
        eye = np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (ctx.npoints, d, d)).copy()
        return LocalArray(eye, (None, None))

    def __repr__(self) -> str:
        return f"Geometry(dim={self._space_dims})"


class NormalExpr(TensorExpr):
    """Outward unit normal vector on a codimension-1 boundary/interface topology."""

    def __init__(self, space_dims: int) -> None:
        self._space_dims = int(space_dims)

    @property
    def shape(self) -> Shape:
        return (self._space_dims,)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        _, _, _, normal = ctx.geom_data()
        if normal is None:
            raise ValueError("Normal vector is only defined on codimension-1 boundary/interface topologies")
        return LocalArray(normal, (None,))

    def __repr__(self) -> str:
        return f"Normal(dim={self._space_dims})"


class JacobianExpr(TensorExpr):
    """Volume/surface integration Jacobian determinant J (scalar)."""

    @property
    def shape(self) -> Shape:
        return ()

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        _, _, detJ, _ = ctx.geom_data()
        return LocalArray(detJ, ())

    def __repr__(self) -> str:
        return "Jacobian()"


class BasisExpr(TensorExpr):
    """Scalar finite element basis of shape (n_dofs,) with sparse element support."""

    def __init__(self, basis_data: Any, name: str = "basis") -> None:
        self.basis_data = basis_data  # TopologyBasis object
        self.name = name

    @property
    def shape(self) -> Shape:
        return (self.basis_data.ndofs,)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        bulk_topo, bulk_elem, xi_bulk, _ = ctx.bulk_eval()
        dofs, vals = self.basis_data.eval_elem(bulk_elem, xi_bulk, deriv=0)
        return LocalArray(vals, (dofs,))

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        bulk_topo, bulk_elem, xi_bulk, jac_bulk = ctx.bulk_eval()
        dofs, dvals_dxi = self.basis_data.eval_elem(bulk_elem, xi_bulk, deriv=1)
        dvals_dx = grad_to_physical(dvals_dxi, jac_bulk)
        return LocalArray(dvals_dx, (dofs, None))

    def vector(self, dim: int) -> "VectorBasisExpr":
        """Create a vector-valued basis of shape (n_dofs * dim, dim)."""
        return VectorBasisExpr(self, dim)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return Zeros(self.shape + arg.shape)

    def __repr__(self) -> str:
        return f"Basis({self.name!r}, ndofs={self.shape[0]})"


class VectorBasisExpr(TensorExpr):
    """Vector-valued basis built from a scalar BasisExpr: shape (n_scalar * dim, dim)."""

    def __init__(self, scalar_basis: BasisExpr, dim: int) -> None:
        self.scalar_basis = scalar_basis
        self.dim = int(dim)

    @property
    def shape(self) -> Shape:
        return (self.scalar_basis.shape[0] * self.dim, self.dim)

    def _interleaved_dofs(self, scalar_dofs: np.ndarray) -> np.ndarray:
        # DOF index for (local_a, comp_c) is scalar_dofs[a] * dim + c
        return (scalar_dofs[:, None] * self.dim + np.arange(self.dim, dtype=np.int64)[None, :]).ravel()

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.scalar_basis.eval_local(ctx)
        s_dofs = loc.dof_indices[0]
        assert s_dofs is not None
        n_pts = ctx.npoints
        n_s = len(s_dofs)
        dofs = self._interleaved_dofs(s_dofs)
        vals = np.zeros((n_pts, n_s, self.dim, self.dim), dtype=np.float64)
        for c in range(self.dim):
            vals[:, :, c, c] = loc.values
        return LocalArray(vals.reshape(n_pts, n_s * self.dim, self.dim), (dofs, None))

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.scalar_basis.eval_grad_local(ctx)
        s_dofs = loc.dof_indices[0]
        assert s_dofs is not None
        n_pts = ctx.npoints
        n_s = len(s_dofs)
        space_d = loc.values.shape[2]
        dofs = self._interleaved_dofs(s_dofs)
        vals = np.zeros((n_pts, n_s, self.dim, self.dim, space_d), dtype=np.float64)
        for c in range(self.dim):
            vals[:, :, c, c, :] = loc.values
        return LocalArray(vals.reshape(n_pts, n_s * self.dim, self.dim, space_d), (dofs, None, None))

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return Zeros(self.shape + arg.shape)

    def __repr__(self) -> str:
        return f"VectorBasis({self.scalar_basis.name!r}, dim={self.dim}, ndofs={self.shape[0]})"


class BasisDotArg(TensorExpr):
    """Contraction of a Basis (axis 0) with a named Argument vector (shape (N,)).

    Produces a dense field of shape basis.shape[1:], while differentiating
    symbolically returns basis moved to the trailing DOF axis (keeping sparsity!).
    """

    def __init__(self, basis: TensorExpr, arg: Argument) -> None:
        if basis.ndim < 1 or arg.ndim != 1 or basis.shape[0] != arg.shape[0]:
            raise ValueError(f"Incompatible shapes for BasisDotArg: {basis.shape} and {arg.shape}")
        self.basis = basis
        self.arg = arg

    @property
    def shape(self) -> Shape:
        return self.basis.shape[1:]

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.basis, self.arg)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        if hit is not None:
            return hit
        new_arg = self.arg._replace(fn)
        new_basis = self.basis._replace(fn)
        if isinstance(new_arg, Argument):
            return BasisDotArg(new_basis, new_arg)
        # Replaced argument with arbitrary expression -> general einsum contraction on axis 0
        return einsum("n...,n->...", new_basis, new_arg)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        if self.arg.name not in ctx.arguments:
            raise KeyError(f"Missing argument value for {self.arg.name!r}")
        arg_vec = ctx.arguments[self.arg.name]
        b_loc = self.basis.eval_local(ctx)
        dofs = b_loc.dof_indices[0]
        if dofs is None:
            vals = np.einsum("pn...,n->p...", b_loc.values, arg_vec)
        else:
            vals = np.einsum("pn...,n->p...", b_loc.values, arg_vec[dofs])
        return LocalArray(vals, b_loc.dof_indices[1:])

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        if self.arg.name not in ctx.arguments:
            raise KeyError(f"Missing argument value for {self.arg.name!r}")
        arg_vec = ctx.arguments[self.arg.name]
        g_loc = self.basis.eval_grad_local(ctx)
        dofs = g_loc.dof_indices[0]
        if dofs is None:
            vals = np.einsum("pn...,n->p...", g_loc.values, arg_vec)
        else:
            vals = np.einsum("pn...,n->p...", g_loc.values, arg_vec[dofs])
        return LocalArray(vals, g_loc.dof_indices[1:])

    def _derivative(self, arg: "Argument") -> TensorExpr:
        if arg.name == self.arg.name:
            if self.basis.ndim == 1:
                return self.basis
            # Move axis 0 (DOF axis) to the end so shape is (*field_shape, ndofs)
            axes = tuple(range(1, self.basis.ndim)) + (0,)
            return transpose(self.basis, axes)
        return Zeros(self.shape + arg.shape)

    def __repr__(self) -> str:
        return f"Field({self.basis}, {self.arg.name})"


class Neg(TensorExpr):
    def __init__(self, operand: TensorExpr) -> None:
        self.operand = operand

    @property
    def shape(self) -> Shape:
        return self.operand.shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else -self.operand._replace(fn)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        return LocalArray(-loc.values, loc.dof_indices)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_grad_local(ctx)
        return LocalArray(-loc.values, loc.dof_indices)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return -self.operand._derivative(arg)


class BinaryOp(TensorExpr):
    def __init__(self, left: TensorExpr, right: TensorExpr) -> None:
        self.left = left
        self.right = right
        self._shape = _broadcast_shape(left.shape, right.shape)

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.left, self.right)


class Add(BinaryOp):
    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else self.left._replace(fn) + self.right._replace(fn)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        if _empty_like_array(a):
            return b
        if _empty_like_array(b):
            return a
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(av + bv, dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_grad_local(ctx)
        b = self.right.eval_grad_local(ctx)
        if _empty_like_array(a):
            return b
        if _empty_like_array(b):
            return a
        # Align all but last axis? Actually spatial dim is last axis, same for both
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(av + bv, dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return self.left._derivative(arg) + self.right._derivative(arg)


class Sub(BinaryOp):
    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else self.left._replace(fn) - self.right._replace(fn)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        if _empty_like_array(a):
            return LocalArray(-b.values, b.dof_indices)
        if _empty_like_array(b):
            return a
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(av - bv, dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_grad_local(ctx)
        b = self.right.eval_grad_local(ctx)
        if _empty_like_array(a):
            return LocalArray(-b.values, b.dof_indices)
        if _empty_like_array(b):
            return a
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(av - bv, dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return self.left._derivative(arg) - self.right._derivative(arg)


class Mul(BinaryOp):
    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else self.left._replace(fn) * self.right._replace(fn)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        if _empty_like_array(a) or _empty_like_array(b):
            return _zeros_sparse(ctx.npoints, self._shape)
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(av * bv, dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        da = self.left.eval_grad_local(ctx)
        db = self.right.eval_grad_local(ctx)
        # Broadcast a, b along trailing spatial axis
        a_exp = LocalArray(a.values[..., None], a.dof_indices + (None,))
        b_exp = LocalArray(b.values[..., None], b.dof_indices + (None,))
        terms = []
        if not (_empty_like_array(da) or _empty_like_array(b_exp)):
            v1, v2, d1 = _align_pair_for_broadcast(da, b_exp)
            terms.append(LocalArray(v1 * v2, d1))
        if not (_empty_like_array(a_exp) or _empty_like_array(db)):
            v1, v2, d2 = _align_pair_for_broadcast(a_exp, db)
            terms.append(LocalArray(v1 * v2, d2))
        if not terms:
            return _zeros_sparse(ctx.npoints, da.values.shape[1:])
        if len(terms) == 1:
            return terms[0]
        v1, v2, d = _align_pair_for_broadcast(terms[0], terms[1])
        return LocalArray(v1 + v2, d)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        # Handle derivative trailing axis alignment: d(a*b)/darg = da * b_exp + a_exp * db
        da = self.left._derivative(arg)
        db = self.right._derivative(arg)
        n_arg = arg.ndim
        b_exp = _expand_trailing(self.right, n_arg)
        a_exp = _expand_trailing(self.left, n_arg)
        return da * b_exp + a_exp * db


class Div(BinaryOp):
    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else self.left._replace(fn) / self.right._replace(fn)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        if _empty_like_array(a):
            return _zeros_sparse(ctx.npoints, self._shape)
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(av / bv, dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        da = self.left.eval_grad_local(ctx)
        db = self.right.eval_grad_local(ctx)
        a_exp = LocalArray(a.values[..., None], a.dof_indices + (None,))
        b_exp = LocalArray(b.values[..., None], b.dof_indices + (None,))
        v_da, v_b1, d1 = _align_pair_for_broadcast(da, b_exp)
        v_a, v_db, d2 = _align_pair_for_broadcast(a_exp, db)
        t1 = LocalArray(v_da * v_b1, d1)
        t2 = LocalArray(v_a * v_db, d2)
        num_a, num_b, dn = _align_pair_for_broadcast(t1, t2)
        num = LocalArray(num_a - num_b, dn)
        den = LocalArray(v_b1 * v_b1, d1)
        vn, vd, dout = _align_pair_for_broadcast(num, den)
        return LocalArray(vn / vd, dout)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        da = self.left._derivative(arg)
        db = self.right._derivative(arg)
        n_arg = arg.ndim
        a_exp = _expand_trailing(self.left, n_arg)
        b_exp = _expand_trailing(self.right, n_arg)
        return (da * b_exp - a_exp * db) / (b_exp * b_exp)


class Pow(BinaryOp):
    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else self.left._replace(fn) ** self.right._replace(fn)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        av, bv, dofs = _align_pair_for_broadcast(a, b)
        return LocalArray(np.power(av, bv), dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        a = self.left.eval_local(ctx)
        b = self.right.eval_local(ctx)
        da = self.left.eval_grad_local(ctx)
        # Fast exact rule for constant exponent b
        b_exp = LocalArray(b.values[..., None], b.dof_indices + (None,))
        a_exp = LocalArray(a.values[..., None], a.dof_indices + (None,))
        va, vb, dab = _align_pair_for_broadcast(a_exp, b_exp)
        pref = LocalArray(vb * np.power(va, vb - 1.0), dab)
        vp, vda, dout = _align_pair_for_broadcast(pref, da)
        return LocalArray(vp * vda, dout)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        da = self.left._derivative(arg)
        db = self.right._derivative(arg)
        n_arg = arg.ndim
        a_exp = _expand_trailing(self.left, n_arg)
        b_exp = _expand_trailing(self.right, n_arg)
        term1 = (b_exp * (a_exp ** (b_exp - 1.0))) * da if not da.is_zero() else Zeros(self._shape + arg.shape)
        if db.is_zero():
            return term1
        term2 = ((a_exp ** b_exp) * log(a_exp)) * db
        return term1 + term2


class Broadcast(TensorExpr):
    def __init__(self, operand: TensorExpr, target_shape: Shape) -> None:
        self.operand = operand
        self._shape = target_shape

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else _broadcast_to_shape(self.operand._replace(fn), self._shape)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        if _empty_like_array(loc):
            return _zeros_sparse(ctx.npoints, self._shape)
        pad = len(self._shape) - loc.ndim
        dofs = (None,) * pad + loc.dof_indices
        vals = loc.values.reshape((loc.npoints,) + (1,) * pad + loc.values.shape[1:])
        out_shape = (loc.npoints,) + tuple(
            vals.shape[k + 1] if dofs[k] is not None else self._shape[k]
            for k in range(len(self._shape))
        )
        return LocalArray(np.broadcast_to(vals, out_shape).copy(), dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        return _broadcast_to_shape(self.operand._derivative(arg), self._shape + arg.shape)


class ExpandTrailing(TensorExpr):
    """Append `extra_dims` singleton axes at the end of operand (for AD chain rule alignment)."""

    def __init__(self, operand: TensorExpr, extra_dims: int) -> None:
        self.operand = operand
        self.extra_dims = extra_dims

    @property
    def shape(self) -> Shape:
        return self.operand.shape + (1,) * self.extra_dims

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else _expand_trailing(self.operand._replace(fn), self.extra_dims)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        if _empty_like_array(loc):
            return _zeros_sparse(ctx.npoints, self.shape)
        new_shape = loc.values.shape + (1,) * self.extra_dims
        return LocalArray(loc.values.reshape(new_shape), loc.dof_indices + (None,) * self.extra_dims)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_grad_local(ctx)
        if _empty_like_array(loc):
            return _zeros_sparse(ctx.npoints, loc.values.shape[1:-1] + (1,) * self.extra_dims + (loc.values.shape[-1],))
        # Put singleton axes before spatial grad axis (last)
        n_before = loc.values.ndim - 1
        new_shape = loc.values.shape[:n_before] + (1,) * self.extra_dims + (loc.values.shape[-1],)
        new_dofs = loc.dof_indices[:-1] + (None,) * self.extra_dims + (loc.dof_indices[-1],)
        return LocalArray(loc.values.reshape(new_shape), new_dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        # Move derivative axes to the very end
        d = self.operand._derivative(arg)
        if d.is_zero():
            return Zeros(self.shape + arg.shape)
        # d has shape (*op_shape, *arg_shape); insert extra singleton dims between op_shape and arg_shape
        return InsertDims(d, self.operand.ndim, self.extra_dims)


class InsertDims(TensorExpr):
    def __init__(self, operand: TensorExpr, at: int, count: int) -> None:
        self.operand = operand
        self.at = at
        self.count = count

    @property
    def shape(self) -> Shape:
        s = self.operand.shape
        return s[: self.at] + (1,) * self.count + s[self.at :]

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else InsertDims(self.operand._replace(fn), self.at, self.count)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        if _empty_like_array(loc):
            return _zeros_sparse(ctx.npoints, self.shape)
        k = self.at + 1
        new_shape = loc.values.shape[:k] + (1,) * self.count + loc.values.shape[k:]
        new_dofs = loc.dof_indices[: self.at] + (None,) * self.count + loc.dof_indices[self.at :]
        return LocalArray(loc.values.reshape(new_shape), new_dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        d = self.operand._derivative(arg)
        return InsertDims(d, self.at, self.count)


def _expand_trailing(expr: TensorExpr, extra: int) -> TensorExpr:
    if extra == 0:
        return expr
    if expr.is_zero():
        return Zeros(expr.shape + (1,) * extra)
    return ExpandTrailing(expr, extra)


class UnaryFunc(TensorExpr):
    """Elementwise smooth scalar unary function with exact analytic derivative."""

    def __init__(
        self,
        name: str,
        operand: TensorExpr,
        func: Callable[[np.ndarray], np.ndarray],
        deriv_func: Callable[[TensorExpr], TensorExpr],
    ) -> None:
        self.name = name
        self.operand = operand
        self._func = func
        self._deriv_func = deriv_func

    @property
    def shape(self) -> Shape:
        return self.operand.shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else UnaryFunc(self.name, self.operand._replace(fn), self._func, self._deriv_func)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        return LocalArray(self._func(loc.values), loc.dof_indices)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        # Chain rule: d(f(u))/dx = f'(u) * du/dx
        df = self._deriv_func(self.operand).eval_local(ctx)
        du = self.operand.eval_grad_local(ctx)
        df_exp = LocalArray(df.values[..., None], df.dof_indices + (None,))
        v1, v2, d = _align_pair_for_broadcast(df_exp, du)
        return LocalArray(v1 * v2, d)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        du = self.operand._derivative(arg)
        if du.is_zero():
            return Zeros(self.shape + arg.shape)
        df = _expand_trailing(self._deriv_func(self.operand), arg.ndim)
        return df * du

    def __repr__(self) -> str:
        return f"{self.name}({self.operand})"


class Transpose(TensorExpr):
    def __init__(self, operand: TensorExpr, axes: Tuple[int, ...]) -> None:
        self.operand = operand
        self.axes = tuple(axes)
        self._shape = tuple(operand.shape[a] for a in self.axes)

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else transpose(self.operand._replace(fn), self.axes)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        perm = (0,) + tuple(a + 1 for a in self.axes)
        dofs = tuple(loc.dof_indices[a] for a in self.axes)
        return LocalArray(np.transpose(loc.values, perm), dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_grad_local(ctx)
        n = len(self.axes)
        perm = (0,) + tuple(a + 1 for a in self.axes) + (n + 1,)
        dofs = tuple(loc.dof_indices[a] for a in self.axes) + (loc.dof_indices[-1],)
        return LocalArray(np.transpose(loc.values, perm), dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        d = self.operand._derivative(arg)
        if d.is_zero():
            return Zeros(self._shape + arg.shape)
        n_op = self.operand.ndim
        axes = self.axes + tuple(range(n_op, n_op + arg.ndim))
        return transpose(d, axes)


class ReduceSum(TensorExpr):
    def __init__(self, operand: TensorExpr, axes: Tuple[int, ...]) -> None:
        self.operand = operand
        self.axes = tuple(sorted(set(axes)))
        self._shape = tuple(s for i, s in enumerate(operand.shape) if i not in self.axes)

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else reduce_sum(self.operand._replace(fn), self.axes)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        if _empty_like_array(loc):
            return _zeros_sparse(ctx.npoints, self._shape)
        arr_axes = tuple(a + 1 for a in self.axes)
        dofs = tuple(d for i, d in enumerate(loc.dof_indices) if i not in self.axes)
        return LocalArray(np.sum(loc.values, axis=arr_axes), dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_grad_local(ctx)
        if _empty_like_array(loc):
            return _zeros_sparse(ctx.npoints, self._shape + (loc.values.shape[-1],))
        arr_axes = tuple(a + 1 for a in self.axes)
        dofs = tuple(d for i, d in enumerate(loc.dof_indices[:-1]) if i not in self.axes) + (loc.dof_indices[-1],)
        return LocalArray(np.sum(loc.values, axis=arr_axes), dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        d = self.operand._derivative(arg)
        if d.is_zero():
            return Zeros(self._shape + arg.shape)
        return reduce_sum(d, self.axes)


class Einsum(TensorExpr):
    """General Einstein summation over one or more tensor expressions.

    Supports both dense spatial axes AND sparse basis/DOF axes cleanly!
    """

    def __init__(self, in_subscripts: Tuple[str, ...], out_subscript: str, operands: Tuple[TensorExpr, ...]) -> None:
        self.in_subscripts = tuple(in_subscripts)
        self.out_subscript = str(out_subscript)
        self.operands = tuple(operands)
        # Validate and infer output shape
        dim_map: Dict[str, int] = {}
        for sub, op in zip(self.in_subscripts, self.operands):
            if len(sub) != op.ndim:
                raise ValueError(f"Einsum subscript {sub!r} does not match operand shape {op.shape}")
            for ch, s in zip(sub, op.shape):
                if ch in dim_map and dim_map[ch] != s:
                    raise ValueError(f"Einsum dimension mismatch for index {ch!r}: {dim_map[ch]} vs {s}")
                dim_map[ch] = s
        self._shape = tuple(dim_map[ch] for ch in self.out_subscript)
        self._dim_map = dim_map
        self._spec = ",".join(self.in_subscripts) + "->" + self.out_subscript

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return self.operands

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        if hit is not None:
            return hit
        new_ops = tuple(op._replace(fn) for op in self.operands)
        if any(op.is_zero() for op in new_ops):
            return Zeros(self._shape)
        return Einsum(self.in_subscripts, self.out_subscript, new_ops)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        locs = [op.eval_local(ctx) for op in self.operands]
        if any(_empty_like_array(l) for l in locs):
            return _zeros_sparse(ctx.npoints, self._shape)
        # Align sparse axes across operands that share the same index character
        idx_dofs: Dict[str, DofIndex] = {}
        vals_list = [l.values for l in locs]
        dofs_list = [list(l.dof_indices) for l in locs]

        # Check which indices are sparse in ANY operand
        sparse_labels = set()
        for sub, dofs in zip(self.in_subscripts, dofs_list):
            for ch, d in zip(sub, dofs):
                if d is not None:
                    sparse_labels.add(ch)

        for label in sorted(sparse_labels):
            # Find all (op_idx, axis_idx) occurrences
            occs = [
                (oi, ai)
                for oi, sub in enumerate(self.in_subscripts)
                for ai, ch in enumerate(sub)
                if ch == label
            ]
            # Intersect if contracted, union if output
            is_output = label in self.out_subscript
            if is_output:
                common: Optional[np.ndarray] = None
                for oi, ai in occs:
                    d = dofs_list[oi][ai]
                    if d is None:
                        raise ValueError(
                            f"Cannot mix dense and sparse index {label!r} in output einsum {self._spec!r}"
                        )
                    common = d if common is None else np.union1d(common, d)
                assert common is not None
                for oi, ai in occs:
                    d = dofs_list[oi][ai]
                    assert d is not None
                    if d.shape != common.shape or not np.array_equal(d, common):
                        pos = np.searchsorted(common, d)
                        arr_ax = ai + 1
                        new_shape = list(vals_list[oi].shape)
                        new_shape[arr_ax] = len(common)
                        new_v = np.zeros(new_shape, dtype=vals_list[oi].dtype)
                        sl = [slice(None)] * vals_list[oi].ndim
                        sl[arr_ax] = pos
                        new_v[tuple(sl)] = vals_list[oi]
                        vals_list[oi] = new_v
                        dofs_list[oi][ai] = common
                idx_dofs[label] = common
            else:
                # Contracted sparse index: only intersection contributes!
                sparse_occs = [(oi, ai) for oi, ai in occs if dofs_list[oi][ai] is not None]
                dense_occs = [(oi, ai) for oi, ai in occs if dofs_list[oi][ai] is None]
                if len(sparse_occs) == len(occs):
                    common = dofs_list[sparse_occs[0][0]][sparse_occs[0][1]]
                    assert common is not None
                    for oi, ai in sparse_occs[1:]:
                        common = np.intersect1d(common, dofs_list[oi][ai])  # type: ignore[arg-type]
                    if len(common) == 0:
                        return _zeros_sparse(ctx.npoints, self._shape)
                    for oi, ai in sparse_occs:
                        d = dofs_list[oi][ai]
                        assert d is not None
                        pos = np.searchsorted(d, common)
                        vals_list[oi] = np.take(vals_list[oi], pos, axis=ai + 1)
                        dofs_list[oi][ai] = common
                else:
                    # Slice dense operands at the sparse index positions!
                    common = dofs_list[sparse_occs[0][0]][sparse_occs[0][1]]
                    assert common is not None
                    for oi, ai in sparse_occs[1:]:
                        common = np.intersect1d(common, dofs_list[oi][ai])  # type: ignore[arg-type]
                    if len(common) == 0:
                        return _zeros_sparse(ctx.npoints, self._shape)
                    for oi, ai in sparse_occs:
                        d = dofs_list[oi][ai]
                        assert d is not None
                        pos = np.searchsorted(d, common)
                        vals_list[oi] = np.take(vals_list[oi], pos, axis=ai + 1)
                        dofs_list[oi][ai] = common
                    for oi, ai in dense_occs:
                        vals_list[oi] = np.take(vals_list[oi], common, axis=ai + 1)
                        dofs_list[oi][ai] = common
                idx_dofs[label] = common

        # Run numpy einsum with leading point axis '0' (use unused char)
        pt_ch = _pick_unused_char("".join(self.in_subscripts) + self.out_subscript, 1)[0]
        full_spec = ",".join(pt_ch + s for s in self.in_subscripts) + "->" + pt_ch + self.out_subscript
        res_vals = np.einsum(full_spec, *vals_list)
        out_dofs = tuple(idx_dofs.get(ch, None) for ch in self.out_subscript)
        return LocalArray(res_vals, out_dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        # Product rule for Einstein summation: differentiate each operand in turn
        g_ch = _pick_unused_char("".join(self.in_subscripts) + self.out_subscript, 1)[0]
        out_sub = self.out_subscript + g_ch
        acc: Optional[LocalArray] = None
        for k in range(len(self.operands)):
            in_subs = list(self.in_subscripts)
            in_subs[k] = in_subs[k] + g_ch
            term_locs = [
                op.eval_grad_local(ctx) if i == k else op.eval_local(ctx)
                for i, op in enumerate(self.operands)
            ]
            if any(_empty_like_array(l) for l in term_locs):
                continue
            # Evaluate via a lightweight helper using aligned arrays
            term = _eval_einsum_locals(tuple(in_subs), out_sub, term_locs, self._shape + (term_locs[k].values.shape[-1],))
            if _empty_like_array(term):
                continue
            if acc is None:
                acc = term
            else:
                v1, v2, d = _align_pair_for_broadcast(acc, term)
                acc = LocalArray(v1 + v2, d)
        if acc is None:
            _, jac, _, _ = ctx.geom_data()
            return _zeros_sparse(ctx.npoints, self._shape + (jac.shape[1],))
        return acc

    def _derivative(self, arg: "Argument") -> TensorExpr:
        used = "".join(self.in_subscripts) + self.out_subscript
        extra_chars = _pick_unused_char(used, arg.ndim)
        out_sub = self.out_subscript + extra_chars
        total: TensorExpr = Zeros(self._shape + arg.shape)
        for k, op in enumerate(self.operands):
            dop = op._derivative(arg)
            if dop.is_zero():
                continue
            subs = list(self.in_subscripts)
            subs[k] = subs[k] + extra_chars
            ops = list(self.operands)
            ops[k] = dop
            total = total + Einsum(tuple(subs), out_sub, tuple(ops))
        return total

    def __repr__(self) -> str:
        return f"Einsum({self._spec!r})"


def _eval_einsum_locals(
    in_subscripts: Tuple[str, ...],
    out_subscript: str,
    locs: list[LocalArray],
    out_shape: Shape,
) -> LocalArray:
    """Evaluate einsum directly on already-computed LocalArrays."""
    idx_dofs: Dict[str, DofIndex] = {}
    vals_list = [l.values for l in locs]
    dofs_list = [list(l.dof_indices) for l in locs]

    sparse_labels = {
        ch
        for sub, dofs in zip(in_subscripts, dofs_list)
        for ch, d in zip(sub, dofs)
        if d is not None
    }
    for label in sorted(sparse_labels):
        occs = [
            (oi, ai)
            for oi, sub in enumerate(in_subscripts)
            for ai, ch in enumerate(sub)
            if ch == label
        ]
        if label in out_subscript:
            common: Optional[np.ndarray] = None
            for oi, ai in occs:
                d = dofs_list[oi][ai]
                if d is not None:
                    common = d if common is None else np.union1d(common, d)
            assert common is not None
            for oi, ai in occs:
                d = dofs_list[oi][ai]
                assert d is not None
                if d.shape != common.shape or not np.array_equal(d, common):
                    pos = np.searchsorted(common, d)
                    new_shape = list(vals_list[oi].shape)
                    new_shape[ai + 1] = len(common)
                    new_v = np.zeros(new_shape, dtype=vals_list[oi].dtype)
                    sl = [slice(None)] * vals_list[oi].ndim
                    sl[ai + 1] = pos
                    new_v[tuple(sl)] = vals_list[oi]
                    vals_list[oi] = new_v
                    dofs_list[oi][ai] = common
            idx_dofs[label] = common
        else:
            sparse_occs = [(oi, ai) for oi, ai in occs if dofs_list[oi][ai] is not None]
            dense_occs = [(oi, ai) for oi, ai in occs if dofs_list[oi][ai] is None]
            common = dofs_list[sparse_occs[0][0]][sparse_occs[0][1]]
            assert common is not None
            for oi, ai in sparse_occs[1:]:
                common = np.intersect1d(common, dofs_list[oi][ai])  # type: ignore[arg-type]
            if len(common) == 0:
                return _zeros_sparse(locs[0].npoints, out_shape)
            for oi, ai in sparse_occs:
                d = dofs_list[oi][ai]
                assert d is not None
                pos = np.searchsorted(d, common)
                vals_list[oi] = np.take(vals_list[oi], pos, axis=ai + 1)
                dofs_list[oi][ai] = common
            for oi, ai in dense_occs:
                vals_list[oi] = np.take(vals_list[oi], common, axis=ai + 1)
                dofs_list[oi][ai] = common
            idx_dofs[label] = common

    pt_ch = _pick_unused_char("".join(in_subscripts) + out_subscript, 1)[0]
    full_spec = ",".join(pt_ch + s for s in in_subscripts) + "->" + pt_ch + out_subscript
    res_vals = np.einsum(full_spec, *vals_list)
    out_dofs = tuple(idx_dofs.get(ch, None) for ch in out_subscript)
    return LocalArray(res_vals, out_dofs)


_ALPHA = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _pick_unused_char(used: str, count: int) -> str:
    if count <= 0:
        return ""
    chosen = []
    for ch in _ALPHA:
        if ch not in used:
            chosen.append(ch)
            if len(chosen) == count:
                return "".join(chosen)
    raise RuntimeError("Ran out of Einstein index letters")


class Grad(TensorExpr):
    """Spatial gradient d(operand)/d(geom) appending one trailing axis of length space_dims."""

    def __init__(self, operand: TensorExpr, geom: TensorExpr) -> None:
        if geom.ndim != 1:
            raise ValueError(f"Geometry must be a 1D vector, got shape {geom.shape}")
        self.operand = operand
        self.geom = geom
        self._shape = operand.shape + (geom.shape[0],)

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand, self.geom)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        if hit is not None:
            return hit
        new_op = self.operand._replace(fn)
        if new_op.is_zero():
            return Zeros(self._shape)
        return Grad(new_op, self.geom._replace(fn))

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        return self.operand.eval_grad_local(ctx)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        dop = self.operand._derivative(arg)
        if dop.is_zero():
            return Zeros(self._shape + arg.shape)
        # Spatial grad appends axis at position operand.ndim (before arg axes!)
        g = Grad(dop, self.geom)
        if arg.ndim == 0:
            return g
        # g has shape (*op_shape, *arg_shape, space_d); move space_d before arg_shape
        n_op = self.operand.ndim
        n_arg = arg.ndim
        axes = tuple(range(n_op)) + (n_op + n_arg,) + tuple(range(n_op, n_op + n_arg))
        return transpose(g, axes)

    def __repr__(self) -> str:
        return f"Grad({self.operand})"


class Take(TensorExpr):
    """Indexing/slicing of a tensor expression."""

    def __init__(self, operand: TensorExpr, item: Any) -> None:
        self.operand = operand
        self.item = item if isinstance(item, tuple) else (item,)
        dummy = np.empty((1,) + operand.shape)
        sliced = dummy[(slice(None),) + self.item]
        self._shape = sliced.shape[1:]

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else Take(self.operand._replace(fn), self.item)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_local(ctx)
        vals = loc.values[(slice(None),) + self.item]
        new_dofs: list[DofIndex] = []
        ax_in = 0
        for it in self.item:
            if it is None or it is np.newaxis:
                new_dofs.append(None)
            elif isinstance(it, (int, np.integer)):
                if loc.dof_indices[ax_in] is not None:
                    raise NotImplementedError("Integer indexing on a sparse DOF axis is not supported")
                ax_in += 1
            elif isinstance(it, slice):
                d = loc.dof_indices[ax_in]
                new_dofs.append(None if d is None else d[it])
                ax_in += 1
            else:
                raise NotImplementedError(f"Unsupported index type: {type(it)}")
        while ax_in < loc.ndim:
            new_dofs.append(loc.dof_indices[ax_in])
            ax_in += 1
        return LocalArray(vals, tuple(new_dofs))

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        loc = self.operand.eval_grad_local(ctx)
        item_full = self.item + (slice(None),) * (loc.ndim - len(self.item))
        vals = loc.values[(slice(None),) + item_full]
        new_dofs: list[DofIndex] = []
        ax_in = 0
        for it in item_full:
            if it is None or it is np.newaxis:
                new_dofs.append(None)
            elif isinstance(it, (int, np.integer)):
                ax_in += 1
            elif isinstance(it, slice):
                d = loc.dof_indices[ax_in]
                new_dofs.append(None if d is None else d[it])
                ax_in += 1
        return LocalArray(vals, tuple(new_dofs))

    def _derivative(self, arg: "Argument") -> TensorExpr:
        d = self.operand._derivative(arg)
        if d.is_zero():
            return Zeros(self._shape + arg.shape)
        pad = (slice(None),) * (d.ndim - len(self.item) - arg.ndim) if d.ndim > len(self.item) + arg.ndim else ()
        return Take(d, self.item + pad + (slice(None),) * arg.ndim)


class Stack(TensorExpr):
    """Stack expressions of identical shape along a new axis."""

    def __init__(self, operands: Sequence[TensorExpr], axis: int = 0) -> None:
        if not operands:
            raise ValueError("Stack requires at least one operand")
        self.operands = tuple(ensure_expr(op) for op in operands)
        base_shape = self.operands[0].shape
        for op in self.operands[1:]:
            if op.shape != base_shape:
                raise ValueError(f"All operands to stack must share shape {base_shape}, got {op.shape}")
        self.axis = axis if axis >= 0 else len(base_shape) + 1 + axis
        self._shape = base_shape[: self.axis] + (len(self.operands),) + base_shape[self.axis :]

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return self.operands

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else Stack([op._replace(fn) for op in self.operands], axis=self.axis)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        locs = [op.eval_local(ctx) for op in self.operands]
        if all(l.is_dense() for l in locs):
            vals = np.stack([l.values for l in locs], axis=self.axis + 1)
            return LocalArray(vals, (None,) * len(self._shape))
        # Align sparse axes across operands
        dofs_union: list[DofIndex] = []
        ndim = locs[0].ndim
        for k in range(ndim):
            common: DofIndex = None
            for l in locs:
                dk = l.dof_indices[k]
                if dk is not None:
                    common = dk if common is None else np.union1d(common, dk)
            dofs_union.append(common)
        aligned_vals = []
        for l in locs:
            if _empty_like_array(l):
                s = (ctx.npoints,) + tuple(
                    len(d) if d is not None else l.values.shape[k + 1]
                    for k, d in enumerate(dofs_union)
                )
                aligned_vals.append(np.zeros(s, dtype=np.float64))
                continue
            v = l.values
            for k, common in enumerate(dofs_union):
                dk = l.dof_indices[k]
                if common is not None and dk is not None and (dk.shape != common.shape or not np.array_equal(dk, common)):
                    pos = np.searchsorted(common, dk)
                    ns = list(v.shape)
                    ns[k + 1] = len(common)
                    nv = np.zeros(ns, dtype=v.dtype)
                    sl = [slice(None)] * v.ndim
                    sl[k + 1] = pos
                    nv[tuple(sl)] = v
                    v = nv
            aligned_vals.append(v)
        vals = np.stack(aligned_vals, axis=self.axis + 1)
        out_dofs = tuple(dofs_union[: self.axis]) + (None,) + tuple(dofs_union[self.axis :])
        return LocalArray(vals, out_dofs)

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        g_ops = [op.eval_grad_local(ctx) for op in self.operands]
        vals = np.stack([g.values for g in g_ops], axis=self.axis + 1)
        dofs = g_ops[0].dof_indices[: self.axis] + (None,) + g_ops[0].dof_indices[self.axis :]
        return LocalArray(vals, dofs)

    def _derivative(self, arg: "Argument") -> TensorExpr:
        d_ops = [op._derivative(arg) for op in self.operands]
        if all(d.is_zero() for d in d_ops):
            return Zeros(self._shape + arg.shape)
        return Stack(d_ops, axis=self.axis)


class SideExpr(TensorExpr):
    """Evaluate operand on a specific side ('plus' or 'minus') of an interior interface."""

    def __init__(self, operand: TensorExpr, side: str) -> None:
        if side not in ("plus", "minus"):
            raise ValueError(f"side must be 'plus' or 'minus', got {side!r}")
        self.operand = operand
        self.side = side

    @property
    def shape(self) -> Shape:
        return self.operand.shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.operand,)

    def _replace(self, fn: Callable[[TensorExpr], Optional[TensorExpr]]) -> TensorExpr:
        hit = fn(self)
        return hit if hit is not None else SideExpr(self.operand._replace(fn), self.side)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        return self.operand.eval_local(ctx.with_side(self.side))

    def eval_grad_local(self, ctx: EvalContext) -> LocalArray:
        return self.operand.eval_grad_local(ctx.with_side(self.side))

    def _derivative(self, arg: "Argument") -> TensorExpr:
        d = self.operand._derivative(arg)
        if d.is_zero():
            return Zeros(self.shape + arg.shape)
        return SideExpr(d, self.side)


class CallableExpr(TensorExpr):
    """Wrap a Python callable f(x) evaluated on physical coordinates x."""

    def __init__(self, geom: TensorExpr, func: Callable[[np.ndarray], np.ndarray], shape: Optional[Shape] = None) -> None:
        self.geom = geom
        self.func = func
        if shape is None:
            # Infer shape with a dummy point
            dummy = np.zeros((1, geom.shape[0]), dtype=np.float64)
            sample = np.asarray(func(dummy), dtype=np.float64)
            if sample.shape[0] != 1:
                raise ValueError(
                    f"CallableExpr function must preserve leading point axis; got shape {sample.shape}"
                )
            shape = sample.shape[1:]
        self._shape = tuple(shape)

    @property
    def shape(self) -> Shape:
        return self._shape

    def _children(self) -> Tuple[TensorExpr, ...]:
        return (self.geom,)

    def eval_local(self, ctx: EvalContext) -> LocalArray:
        x = self.geom.eval_dense(ctx)
        vals = np.asarray(self.func(x), dtype=np.float64)
        if vals.shape != (ctx.npoints,) + self._shape:
            vals = np.broadcast_to(vals, (ctx.npoints,) + self._shape).copy()
        return LocalArray(vals, (None,) * len(self._shape))


# ---------------------------------------------------------------------------
# Public Functional API (inspired by Nutils v7 function module)
# ---------------------------------------------------------------------------

def constant(value: Any) -> Constant:
    return Constant(value)


def argument(name: str, shape: Union[int, Shape]) -> Argument:
    if isinstance(shape, int):
        shape = (shape,)
    return Argument(name, shape)


def zeros(shape: Shape) -> Zeros:
    return Zeros(shape)


def kronecker(dim: int) -> Constant:
    return Constant(kronecker_delta(dim))


def levi(dim: int) -> Constant:
    return Constant(levi_civita(dim))


def dotarg(basis: TensorExpr, arg: Union[str, Argument]) -> TensorExpr:
    if isinstance(arg, str):
        arg = Argument(arg, (basis.shape[0],))
    return BasisDotArg(basis, arg)


def transpose(expr: TensorExpr, axes: Optional[Sequence[int]] = None) -> TensorExpr:
    e = ensure_expr(expr)
    if axes is None:
        axes = tuple(reversed(range(e.ndim)))
    else:
        axes = tuple(a if a >= 0 else e.ndim + a for a in axes)
    if axes == tuple(range(e.ndim)):
        return e
    if e.is_zero():
        return Zeros(tuple(e.shape[a] for a in axes))
    return Transpose(e, axes)


def reduce_sum(expr: TensorExpr, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> TensorExpr:
    e = ensure_expr(expr)
    if axis is None:
        axes = tuple(range(e.ndim))
    elif isinstance(axis, int):
        axes = (axis if axis >= 0 else e.ndim + axis,)
    else:
        axes = tuple(a if a >= 0 else e.ndim + a for a in axis)
    if not axes:
        return e
    if e.is_zero():
        return Zeros(tuple(s for i, s in enumerate(e.shape) if i not in axes))
    return ReduceSum(e, axes)


def einsum(spec: str, *operands: Any) -> TensorExpr:
    """Create an Einstein summation expression, e.g. einsum('ij,j->i', A, b)."""
    lhs, rhs = spec.split("->")
    in_subs = tuple(s.strip() for s in lhs.split(","))
    out_sub = rhs.strip()
    ops = tuple(ensure_expr(op) for op in operands)
    if any(op.is_zero() for op in ops):
        dim_map: Dict[str, int] = {}
        for sub, op in zip(in_subs, ops):
            for ch, s in zip(sub, op.shape):
                dim_map[ch] = s
        return Zeros(tuple(dim_map[ch] for ch in out_sub))
    return Einsum(in_subs, out_sub, ops)


def dot(a: Any, b: Any, axes: Optional[Union[int, Tuple[int, int]]] = None) -> TensorExpr:
    """Contract two tensors along specified axes (default: last of a and first of b)."""
    ea, eb = ensure_expr(a), ensure_expr(b)
    if ea.ndim == 0 or eb.ndim == 0:
        return ea * eb
    if axes is None:
        ax_a, ax_b = ea.ndim - 1, 0
    elif isinstance(axes, int):
        ax_a = axes if axes >= 0 else ea.ndim + axes
        ax_b = axes if axes >= 0 else eb.ndim + axes
    else:
        ax_a = axes[0] if axes[0] >= 0 else ea.ndim + axes[0]
        ax_b = axes[1] if axes[1] >= 0 else eb.ndim + axes[1]
    if ea.shape[ax_a] != eb.shape[ax_b]:
        raise ValueError(f"dot shape mismatch: {ea.shape} axis {ax_a} vs {eb.shape} axis {ax_b}")
    free_a = _pick_unused_char("", ea.ndim - 1)
    c_ch = _pick_unused_char(free_a, 1)
    free_b = _pick_unused_char(free_a + c_ch, eb.ndim - 1)
    sub_a = free_a[:ax_a] + c_ch + free_a[ax_a:]
    sub_b = free_b[:ax_b] + c_ch + free_b[ax_b:]
    return einsum(f"{sub_a},{sub_b}->{free_a}{free_b}", ea, eb)


def matmul(a: Any, b: Any) -> TensorExpr:
    return dot(a, b, axes=(-1, 0))


def outer(a: Any, b: Any) -> TensorExpr:
    ea, eb = ensure_expr(a), ensure_expr(b)
    sub_a = _pick_unused_char("", ea.ndim)
    sub_b = _pick_unused_char(sub_a, eb.ndim)
    return einsum(f"{sub_a},{sub_b}->{sub_a}{sub_b}", ea, eb)


def inner(a: Any, b: Any) -> TensorExpr:
    ea, eb = ensure_expr(a), ensure_expr(b)
    if ea.shape != eb.shape:
        raise ValueError(f"inner requires equal shapes, got {ea.shape} vs {eb.shape}")
    sub = _pick_unused_char("", ea.ndim)
    return einsum(f"{sub},{sub}->", ea, eb)


def trace(a: TensorExpr) -> TensorExpr:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"trace requires square 2D tensor, got {a.shape}")
    return einsum("ii->", a)


def stack(operands: Sequence[Any], axis: int = 0) -> TensorExpr:
    return Stack(operands, axis=axis)


def grad(expr: TensorExpr, geom: TensorExpr) -> TensorExpr:
    e = ensure_expr(expr)
    if e.is_zero():
        return Zeros(e.shape + (geom.shape[0],))
    return Grad(e, geom)


def symgrad(vec: TensorExpr, geom: TensorExpr) -> TensorExpr:
    """Symmetric gradient 0.5 * (grad(u) + grad(u)^T)."""
    g = grad(vec, geom)
    if g.ndim < 2:
        raise ValueError(f"symgrad requires vector field, got grad shape {g.shape}")
    # Swap last two axes (component and spatial derivative)
    axes = tuple(range(g.ndim - 2)) + (g.ndim - 1, g.ndim - 2)
    return 0.5 * (g + transpose(g, axes))


def div(vec: TensorExpr, geom: TensorExpr) -> TensorExpr:
    """Divergence of a vector (or last two axes of a tensor)."""
    g = grad(vec, geom)
    if g.ndim < 2 or g.shape[-1] != g.shape[-2]:
        raise ValueError(f"div requires compatible vector/tensor field, got grad shape {g.shape}")
    prefix = _pick_unused_char("i", g.ndim - 2)
    return einsum(f"{prefix}ii->{prefix}", g)


def curl(vec: TensorExpr, geom: TensorExpr) -> TensorExpr:
    """Curl of a 2D (returns scalar) or 3D (returns 3-vector) field."""
    dim = geom.shape[0]
    g = grad(vec, geom)
    if dim == 2:
        if g.ndim == 2:
            # du_1/dx_0 - du_0/dx_1
            return g[1, 0] - g[0, 1]
    if dim == 3 and g.ndim == 2:
        eps = Constant(levi_civita(3))
        return einsum("ijk,kj->i", eps, g)
    raise ValueError(f"curl supported for 2D/3D vector fields, got shape {vec.shape} in dim {dim}")


def laplace(expr: TensorExpr, geom: TensorExpr) -> TensorExpr:
    """Scalar/component Laplacian div(grad(expr))."""
    return div(grad(expr, geom), geom)


def norm2(expr: TensorExpr) -> TensorExpr:
    """Euclidean (Frobenius) norm sqrt(sum(expr^2))."""
    return sqrt(inner(expr, expr))


def opposite(expr: TensorExpr) -> TensorExpr:
    """Evaluate expression on the opposite ('minus') side of an interior interface."""
    return SideExpr(ensure_expr(expr), "minus")


def jump(expr: TensorExpr) -> TensorExpr:
    """Jump across an interior interface: f^+ - f^-."""
    e = ensure_expr(expr)
    return SideExpr(e, "plus") - SideExpr(e, "minus")


def mean(expr: TensorExpr) -> TensorExpr:
    """Average across an interior interface: 0.5 * (f^+ + f^-)."""
    e = ensure_expr(expr)
    return 0.5 * (SideExpr(e, "plus") + SideExpr(e, "minus"))


def field_from_func(geom: TensorExpr, func: Callable[[np.ndarray], np.ndarray], shape: Optional[Shape] = None) -> TensorExpr:
    """Wrap an analytic Python function f(x) into a symbolic expression."""
    return CallableExpr(geom, func, shape=shape)


# Smooth elementary math functions with exact analytic derivatives
def sin(x: Any) -> TensorExpr:
    return UnaryFunc("sin", ensure_expr(x), np.sin, cos)


def cos(x: Any) -> TensorExpr:
    return UnaryFunc("cos", ensure_expr(x), np.cos, lambda u: -sin(u))


def tan(x: Any) -> TensorExpr:
    return UnaryFunc("tan", ensure_expr(x), np.tan, lambda u: 1.0 / (cos(u) ** 2))


def exp(x: Any) -> TensorExpr:
    return UnaryFunc("exp", ensure_expr(x), np.exp, exp)


def log(x: Any) -> TensorExpr:
    return UnaryFunc("log", ensure_expr(x), np.log, lambda u: 1.0 / u)


def sqrt(x: Any) -> TensorExpr:
    return UnaryFunc("sqrt", ensure_expr(x), np.sqrt, lambda u: 0.5 / sqrt(u))


def sinh(x: Any) -> TensorExpr:
    return UnaryFunc("sinh", ensure_expr(x), np.sinh, cosh)


def cosh(x: Any) -> TensorExpr:
    return UnaryFunc("cosh", ensure_expr(x), np.cosh, sinh)


def tanh(x: Any) -> TensorExpr:
    return UnaryFunc("tanh", ensure_expr(x), np.tanh, lambda u: 1.0 / (cosh(u) ** 2))


def arctan(x: Any) -> TensorExpr:
    return UnaryFunc("arctan", ensure_expr(x), np.arctan, lambda u: 1.0 / (1.0 + u * u))


def abs_(x: Any) -> TensorExpr:
    return UnaryFunc("abs", ensure_expr(x), np.abs, lambda u: UnaryFunc("sign", u, np.sign, lambda _: Constant(0.0)))


def derivative(expr: TensorExpr, arg: Union[str, Argument]) -> TensorExpr:
    """Differentiate `expr` symbolically with respect to `arg`."""
    return expr.derivative(arg)


def replace_arguments(expr: TensorExpr, mapping: Mapping[str, Any]) -> TensorExpr:
    """Replace named arguments in `expr` with arrays or expressions."""
    return expr(**mapping)
