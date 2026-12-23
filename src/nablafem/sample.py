"""Quadrature sampling, integration, and matrix/vector assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import matrix as mat_mod
from .function import Argument, EvalContext, LocalArray, TensorExpr, ensure_expr
from .matrix.base import Matrix
from .points import Points
from .sparse import SparseMatrixCOO, add_vector_block


def _accumulate_local_into_result(
    result: Any,
    loc: LocalArray,
    point_weights: np.ndarray,
    logical_shape: Tuple[int, ...],
) -> None:
    """Integrate a LocalArray over quadrature points and scatter into `result`."""
    if any(d is not None and len(d) == 0 for d in loc.dof_indices):
        return
    # Multiply along point axis 0 and sum
    w = point_weights.reshape((-1,) + (1,) * loc.ndim)
    integrated = np.sum(loc.values * w, axis=0)
    ndim = len(logical_shape)

    if ndim == 0:
        result[0] += float(integrated)
        return
    if ndim == 1:
        d0 = loc.dof_indices[0]
        if d0 is None:
            result += integrated
        else:
            add_vector_block(result, d0, integrated)
        return
    if ndim == 2 and isinstance(result, SparseMatrixCOO):
        d0, d1 = loc.dof_indices
        if d0 is None:
            d0 = np.arange(logical_shape[0], dtype=np.int64)
        if d1 is None:
            d1 = np.arange(logical_shape[1], dtype=np.int64)
        result.add_block(d0, d1, integrated)
        return
    # General dense ND fallback
    if loc.is_dense():
        result += integrated
    else:
        grid = [
            np.arange(logical_shape[k], dtype=np.int64) if d is None else d
            for k, d in enumerate(loc.dof_indices)
        ]
        result[np.ix_(*grid)] += integrated


class Sample:
    """A quadrature or evaluation sample over a topology."""

    def __init__(
        self,
        topology: Any,
        scheme: str = "gauss",
        degree: int = 1,
        points_per_elem: Optional[Sequence[Points]] = None,
    ) -> None:
        self.topology = topology
        self.scheme = scheme
        self.degree = int(degree)
        if points_per_elem is not None:
            self._points = list(points_per_elem)
        else:
            self._points = [
                topology.element_ref(e).getpoints(scheme, self.degree)
                for e in range(topology.nelems)
            ]

    @property
    def npoints(self) -> int:
        return sum(p.npoints for p in self._points)

    def points_for(self, elem_idx: int) -> Points:
        return self._points[elem_idx]

    def eval(
        self,
        expr: Union[str, TensorExpr, Sequence[TensorExpr]],
        arguments: Optional[Mapping[str, np.ndarray]] = None,
        **kw_arguments: np.ndarray,
    ) -> Any:
        """Evaluate one or more expressions at all sample points, returning dense arrays."""
        args = dict(arguments or {})
        args.update(kw_arguments)

        if isinstance(expr, (tuple, list)):
            return tuple(self.eval(e, arguments=args) for e in expr)

        e = ensure_expr(expr)
        chunks = []
        for elem_idx in range(self.topology.nelems):
            pts = self._points[elem_idx]
            if pts.npoints == 0:
                continue
            ctx = EvalContext(self.topology, elem_idx, pts.coords, arguments=args)
            chunks.append(e.eval_dense(ctx))
        if not chunks:
            return np.zeros((0,) + e.shape, dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    def integrate(
        self,
        expr: TensorExpr,
        arguments: Optional[Mapping[str, np.ndarray]] = None,
        *,
        backend: Optional[str] = None,
        **kw_arguments: np.ndarray,
    ) -> Union[float, np.ndarray, Matrix]:
        """Integrate an expression over the sample using quadrature weights."""
        args = dict(arguments or {})
        args.update(kw_arguments)
        e = ensure_expr(expr)
        shape = e.shape
        ndim = len(shape)

        if ndim == 0:
            acc: Any = np.zeros(1, dtype=np.float64)
        elif ndim == 1:
            acc = np.zeros(shape, dtype=np.float64)
        elif ndim == 2 and (shape[0] > 6 or shape[1] > 6):
            acc = SparseMatrixCOO(shape)
        else:
            acc = np.zeros(shape, dtype=np.float64)

        for elem_idx in range(self.topology.nelems):
            pts = self._points[elem_idx]
            if pts.npoints == 0:
                continue
            if pts.weights is None:
                raise ValueError(f"Sample scheme {self.scheme!r} has no quadrature weights")
            ctx = EvalContext(self.topology, elem_idx, pts.coords, arguments=args)
            loc = e.eval_local(ctx)
            _accumulate_local_into_result(acc, loc, pts.weights, shape)

        if ndim == 0:
            return float(acc[0])
        if isinstance(acc, SparseMatrixCOO):
            return mat_mod.from_scipy(acc.to_scipy_csr(), backend=backend)
        if ndim == 2 and backend is not None:
            return mat_mod.from_array(acc, backend=backend)
        return acc

    def integrate_w(
        self,
        expr: TensorExpr,
        arguments: Optional[Mapping[str, np.ndarray]] = None,
        *,
        backend: Optional[str] = None,
        **kw_arguments: np.ndarray,
    ) -> Union[float, np.ndarray, Matrix]:
        """Integrate expr * detJ (automatically multiplying by the geometric Jacobian determinant)."""
        from .function import JacobianExpr

        return self.integrate(ensure_expr(expr) * JacobianExpr(), arguments=arguments, backend=backend, **kw_arguments)

    def __repr__(self) -> str:
        return f"Sample(nelems={self.topology.nelems}, npoints={self.npoints}, scheme={self.scheme!r}, degree={self.degree})"


class Integral:
    """Symbolic sum of (sample, expression) integrals supporting differentiation.

    - Combine integrals on bulk, boundary, and interfaces using ``+``, ``-``, ``*``.
    - Differentiate w.r.t. named arguments via ``integral.derivative('u')``.
    - Evaluate numerically via ``integral.eval(u=vec)`` or ``integral.eval(**args)``.
    """

    def __init__(self, terms: Sequence[Tuple[Sample, TensorExpr]] = ()) -> None:
        self._terms: list[Tuple[Sample, TensorExpr]] = [(s, ensure_expr(e)) for s, e in terms]
        if self._terms:
            base = self._terms[0][1].shape
            for _, e in self._terms[1:]:
                if e.shape != base:
                    raise ValueError(f"Integral term shape mismatch: {base} vs {e.shape}")
            self._shape: Tuple[int, ...] = base
        else:
            self._shape = ()

    @classmethod
    def single(cls, sample: Sample, expr: TensorExpr) -> "Integral":
        return cls([(sample, expr)])

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def terms(self) -> Tuple[Tuple[Sample, TensorExpr], ...]:
        return tuple(self._terms)

    def arguments_used(self) -> Dict[str, Argument]:
        out: Dict[str, Argument] = {}
        for _, expr in self._terms:
            expr._collect_arguments(out)
        return out

    def derivative(self, arg: Union[str, Argument]) -> "Integral":
        """Differentiate every integral term symbolically w.r.t. `arg`."""
        arg_obj: Optional[Argument]
        if isinstance(arg, str):
            used = self.arguments_used()
            arg_obj = used.get(arg)
            if arg_obj is None:
                raise KeyError(f"Argument {arg!r} does not appear in integral")
        else:
            arg_obj = arg

        new_terms: list[Tuple[Sample, TensorExpr]] = []
        for sample, expr in self._terms:
            d = expr.derivative(arg_obj)
            if not d.is_zero():
                new_terms.append((sample, d))
        if not new_terms:
            # Return zero integral with expected shape
            from .function import Zeros

            if self._terms:
                return Integral([(self._terms[0][0], Zeros(self._shape + arg_obj.shape))])
            return Integral()
        return Integral(new_terms)

    def eval(
        self,
        arguments: Optional[Mapping[str, np.ndarray]] = None,
        *,
        backend: Optional[str] = None,
        **kw_arguments: np.ndarray,
    ) -> Union[float, np.ndarray, Matrix]:
        args = dict(arguments or {})
        args.update(kw_arguments)
        if not self._terms:
            return 0.0
        total: Any = None
        for sample, expr in self._terms:
            val = sample.integrate(expr, arguments=args, backend=backend)
            if total is None:
                total = val
            else:
                if isinstance(total, Matrix) and not isinstance(val, Matrix):
                    val = mat_mod.from_array(val, backend=backend)
                elif isinstance(val, Matrix) and not isinstance(total, Matrix):
                    total = mat_mod.from_array(total, backend=backend)
                total = total + val
        return total

    def __neg__(self) -> "Integral":
        return Integral([(s, -e) for s, e in self._terms])

    def __add__(self, other: Any) -> "Integral":
        if isinstance(other, Integral):
            if not self._terms:
                return other
            if not other._terms:
                return self
            return Integral(self._terms + other._terms)
        if other == 0:
            return self
        return NotImplemented

    def __radd__(self, other: Any) -> "Integral":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Integral":
        if isinstance(other, Integral):
            return self.__add__(-other)
        if other == 0:
            return self
        return NotImplemented

    def __mul__(self, scalar: Any) -> "Integral":
        if isinstance(scalar, (int, float, np.number)):
            return Integral([(s, float(scalar) * e) for s, e in self._terms])
        return NotImplemented

    def __rmul__(self, scalar: Any) -> "Integral":
        return self.__mul__(scalar)

    def __truediv__(self, scalar: Any) -> "Integral":
        if isinstance(scalar, (int, float, np.number)):
            return Integral([(s, e / float(scalar)) for s, e in self._terms])
        return NotImplemented

    def __repr__(self) -> str:
        return f"Integral(shape={self._shape}, nterms={len(self._terms)})"
