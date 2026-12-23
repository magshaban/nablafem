"""Abstract matrix interface for pluggable linear solver backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


class Matrix(ABC):
    """Abstract sparse or dense 2D linear operator for FEM systems."""

    @property
    @abstractmethod
    def shape(self) -> Tuple[int, int]: ...

    @abstractmethod
    def toarray(self) -> np.ndarray:
        """Return dense NumPy array representation."""

    @abstractmethod
    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Compute matrix-vector product A @ x."""

    @abstractmethod
    def submatrix(self, rows: np.ndarray, cols: np.ndarray) -> "Matrix":
        """Extract submatrix A[np.ix_(rows, cols)]."""

    @abstractmethod
    def solve(
        self,
        rhs: np.ndarray,
        *,
        solver: str = "direct",
        atol: float = 1e-10,
        rtol: float = 1e-10,
        maxiter: Optional[int] = None,
        x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve A x = rhs."""

    @abstractmethod
    def __add__(self, other: "Matrix") -> "Matrix": ...

    @abstractmethod
    def __mul__(self, scalar: float) -> "Matrix": ...

    def __rmul__(self, scalar: float) -> "Matrix":
        return self.__mul__(scalar)

    def __neg__(self) -> "Matrix":
        return self.__mul__(-1.0)

    def __sub__(self, other: "Matrix") -> "Matrix":
        return self.__add__(-other)

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        return self.matvec(x)

    def solve_constrained(
        self,
        rhs: np.ndarray,
        constrain: Optional[np.ndarray] = None,
        **solver_kwargs: object,
    ) -> np.ndarray:
        """Solve A x = rhs subject to Dirichlet constraints where constrain[i] is finite.

        Constrained entries keep their prescribed value; free entries satisfy
        the reduced linear system A_ff x_f = rhs_f - A_fc x_c.
        """
        rhs = np.asarray(rhs, dtype=np.float64)
        n = self.shape[0]
        if constrain is None:
            return self.solve(rhs, **solver_kwargs)  # type: ignore[arg-type]

        constrain = np.asarray(constrain, dtype=np.float64)
        if constrain.shape != (n,):
            raise ValueError(f"constrain shape {constrain.shape} != ({n},)")

        is_fixed = ~np.isnan(constrain)
        x = np.where(is_fixed, constrain, 0.0)
        free = np.flatnonzero(~is_fixed)
        if len(free) == 0:
            return x

        adjusted_rhs = rhs - self.matvec(x)
        sub_A = self.submatrix(free, free)
        x_free = sub_A.solve(adjusted_rhs[free], **solver_kwargs)  # type: ignore[arg-type]
        x[free] = x_free
        return x

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(shape={self.shape})"
