"""Linear, nonlinear (Newton-Raphson), optimization, and time-stepping solvers."""

from __future__ import annotations

from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .matrix.base import Matrix
from .sample import Integral


def _normalize_constrain(
    target: str,
    size: int,
    constrain: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]],
) -> np.ndarray:
    """Return a float64 constraint array of length `size` (NaN = free DOF)."""
    if constrain is None:
        return np.full(size, np.nan, dtype=np.float64)
    if isinstance(constrain, Mapping):
        if target in constrain:
            arr = np.asarray(constrain[target], dtype=np.float64)
        else:
            return np.full(size, np.nan, dtype=np.float64)
    else:
        arr = np.asarray(constrain, dtype=np.float64)
    if arr.shape != (size,):
        raise ValueError(f"constrain shape {arr.shape} does not match target {target!r} size ({size},)")
    return arr.copy()


def _initial_guess(
    target: str,
    size: int,
    constrain: np.ndarray,
    lhs0: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]],
) -> np.ndarray:
    if lhs0 is None:
        x = np.zeros(size, dtype=np.float64)
    elif isinstance(lhs0, Mapping):
        x = np.asarray(lhs0.get(target, np.zeros(size)), dtype=np.float64).copy()
    else:
        x = np.asarray(lhs0, dtype=np.float64).copy()
    fixed = ~np.isnan(constrain)
    x[fixed] = constrain[fixed]
    return x


def _assemble_system(
    residual: Integral,
    jacobian: Integral,
    target: str,
    x: np.ndarray,
    base_args: Mapping[str, np.ndarray],
    backend: Optional[str] = None,
) -> Tuple[np.ndarray, Matrix]:
    args = dict(base_args)
    args[target] = x
    res = np.asarray(residual.eval(arguments=args, backend=backend), dtype=np.float64)
    jac = jacobian.eval(arguments=args, backend=backend)
    if not isinstance(jac, Matrix):
        from . import matrix as mat_mod

        jac = mat_mod.from_array(jac, backend=backend)
    return res, jac


def solve_linear(
    target: str,
    residual: Integral,
    *,
    constrain: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    solver: str = "direct",
    backend: Optional[str] = None,
    **solver_kwargs: object,
) -> np.ndarray:
    """Solve a linear weak form ``residual(x) = 0`` in a single step.

    Computes the exact Jacobian ``J = d(residual)/d(target)`` via symbolic AD,
    evaluates ``R0 = residual(0)``, and solves ``J x = -R0`` with Dirichlet constraints.
    """
    used = residual.arguments_used()
    if target not in used:
        raise KeyError(f"Target argument {target!r} not found in residual")
    size = used[target].shape[0]
    cons = _normalize_constrain(target, size, constrain)
    base_args = dict(arguments or {})
    jacobian = residual.derivative(target)

    x0 = np.zeros(size, dtype=np.float64)
    r0, J = _assemble_system(residual, jacobian, target, x0, base_args, backend=backend)
    return J.solve_constrained(-r0, constrain=cons, solver=solver, **solver_kwargs)


def newton(
    target: str,
    residual: Integral,
    *,
    lhs0: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    constrain: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    tol: float = 1e-10,
    maxiter: int = 30,
    linesearch: bool = True,
    solver: str = "direct",
    backend: Optional[str] = None,
    verbose: bool = False,
    **solver_kwargs: object,
) -> np.ndarray:
    """Solve a nonlinear weak form ``residual(x) = 0`` using Newton-Raphson.

    Includes optional Armijo backtracking line search for global convergence.
    """
    used = residual.arguments_used()
    if target not in used:
        raise KeyError(f"Target argument {target!r} not found in residual")
    size = used[target].shape[0]
    cons = _normalize_constrain(target, size, constrain)
    free = np.isnan(cons)
    base_args = dict(arguments or {})
    jacobian = residual.derivative(target)

    x = _initial_guess(target, size, cons, lhs0)
    if not np.any(free):
        return x

    for it in range(maxiter + 1):
        res, J = _assemble_system(residual, jacobian, target, x, base_args, backend=backend)
        res_free_norm = float(np.linalg.norm(res[free]))
        if verbose:
            print(f"[newton] iter {it:2d}: |R| = {res_free_norm:.3e}")
        if res_free_norm <= tol:
            return x
        if it == maxiter:
            raise RuntimeError(
                f"Newton solver did not converge in {maxiter} iterations (|R| = {res_free_norm:.3e})"
            )

        # Solve J dx = -R with zero update on constrained DOFs
        zero_cons = np.where(free, np.nan, 0.0)
        dx = J.solve_constrained(-res, constrain=zero_cons, solver=solver, **solver_kwargs)

        step = 1.0
        if linesearch:
            for _ in range(15):
                x_try = x + step * dx
                args_try = dict(base_args)
                args_try[target] = x_try
                res_try = np.asarray(residual.eval(arguments=args_try, backend=backend), dtype=np.float64)
                if float(np.linalg.norm(res_try[free])) < (1.0 - 1e-4 * step) * res_free_norm:
                    break
                step *= 0.5
        x = x + step * dx
        # Keep constrained entries exact
        fixed = ~free
        x[fixed] = cons[fixed]

    return x


def optimize(
    target: str,
    functional: Integral,
    *,
    droptol: Optional[float] = None,
    lhs0: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    constrain: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    tol: float = 1e-10,
    maxiter: int = 30,
    linesearch: bool = True,
    solver: str = "direct",
    backend: Optional[str] = None,
    **solver_kwargs: object,
) -> np.ndarray:
    """Minimize a scalar Integral functional w.r.t. `target`.

    When `droptol` is set (e.g. ``1e-15``), DOFs whose diagonal Hessian entry
    is ``<= droptol`` are left unconstrained as ``np.nan``. This enables
    variational L2 boundary projection for Dirichlet constraints::

        sqr = domain.boundary['left'].integral('(u - g)^2 dS', degree=4)
        cons = solver.optimize('lhs', sqr, droptol=1e-15)
    """
    if functional.ndim != 0:
        raise ValueError(f"optimize requires scalar functional, got shape {functional.shape}")
    residual = functional.derivative(target)
    used = functional.arguments_used()
    size = used[target].shape[0]
    cons = _normalize_constrain(target, size, constrain)
    base_args = dict(arguments or {})

    if droptol is not None:
        hess = residual.derivative(target)
        x0 = _initial_guess(target, size, cons, lhs0)
        args0 = dict(base_args)
        args0[target] = x0
        H0 = hess.eval(arguments=args0, backend=backend)
        diag = np.abs(np.diag(H0.toarray()) if isinstance(H0, Matrix) else np.diag(np.asarray(H0)))
        inactive = diag <= droptol
        # Mark inactive DOFs as temporarily pinned at 0 during solve, then restore NaN
        solve_cons = cons.copy()
        solve_cons[inactive] = 0.0
        if np.all(~np.isnan(solve_cons)):
            out = np.full(size, np.nan, dtype=np.float64)
            fixed = ~np.isnan(cons)
            out[fixed] = cons[fixed]
            return out
        sol = newton(
            target,
            residual,
            lhs0=lhs0,
            constrain=solve_cons,
            arguments=base_args,
            tol=tol,
            maxiter=maxiter,
            linesearch=linesearch,
            solver=solver,
            backend=backend,
            **solver_kwargs,
        )
        sol[inactive & np.isnan(cons)] = np.nan
        return sol

    return newton(
        target,
        residual,
        lhs0=lhs0,
        constrain=cons,
        arguments=base_args,
        tol=tol,
        maxiter=maxiter,
        linesearch=linesearch,
        solver=solver,
        backend=backend,
        **solver_kwargs,
    )


def theta_method(
    target: str,
    residual: Integral,
    inertia: Integral,
    *,
    timestep: float,
    lhs0: np.ndarray,
    theta: float = 0.5,
    nsteps: Optional[int] = None,
    target0: Optional[str] = None,
    constrain: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    tol: float = 1e-10,
    maxiter: int = 25,
    solver: str = "direct",
    backend: Optional[str] = None,
) -> Iterator[np.ndarray]:
    """Advance ``d(inertia)/dt + residual = 0`` with the generalized theta method.

    - ``theta = 1.0``: Backward (implicit) Euler
    - ``theta = 0.5``: Crank-Nicolson
    """
    dt = float(timestep)
    if dt <= 0.0:
        raise ValueError("timestep must be positive")
    if not (0.0 < theta <= 1.0):
        raise ValueError("theta must be in (0, 1]")

    y = np.asarray(lhs0, dtype=np.float64).copy()
    base_args = dict(arguments or {})
    inv_dt = 1.0 / dt

    # Build step residual: (inertia(y) - inertia(y_old))/dt + theta*res(y) + (1-theta)*res(y_old) = 0
    step_num = 0
    while nsteps is None or step_num < nsteps:
        args_old = dict(base_args)
        args_old[target] = y
        m_old = np.asarray(inertia.eval(arguments=args_old, backend=backend), dtype=np.float64)
        r_old = np.asarray(residual.eval(arguments=args_old, backend=backend), dtype=np.float64)
        rhs_fixed = -inv_dt * m_old + (1.0 - theta) * r_old

        step_res = inv_dt * inertia + theta * residual
        # Solve step_res(y_new) + rhs_fixed = 0 using inline Newton loop
        used = step_res.arguments_used()
        size = used[target].shape[0]
        cons = _normalize_constrain(target, size, constrain)
        free = np.isnan(cons)
        jac_expr = step_res.derivative(target)

        y_new = y.copy()
        fixed = ~free
        y_new[fixed] = cons[fixed]

        for it in range(maxiter + 1):
            r_cur, J = _assemble_system(step_res, jac_expr, target, y_new, base_args, backend=backend)
            total_r = r_cur + rhs_fixed
            norm = float(np.linalg.norm(total_r[free]))
            if norm <= tol:
                break
            if it == maxiter:
                raise RuntimeError(f"Time step {step_num + 1} failed to converge (|R| = {norm:.3e})")
            zero_cons = np.where(free, np.nan, 0.0)
            dy = J.solve_constrained(-total_r, constrain=zero_cons, solver=solver)
            y_new = y_new + dy
            y_new[fixed] = cons[fixed]

        y = y_new
        step_num += 1
        yield y.copy()


def impliciteuler(
    target: str,
    residual: Integral,
    inertia: Integral,
    *,
    timestep: float,
    lhs0: np.ndarray,
    nsteps: Optional[int] = None,
    constrain: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    arguments: Optional[Mapping[str, np.ndarray]] = None,
    tol: float = 1e-10,
    maxiter: int = 25,
    solver: str = "direct",
    backend: Optional[str] = None,
) -> Iterator[np.ndarray]:
    """Implicit (backward) Euler time stepping generator."""
    return theta_method(
        target,
        residual,
        inertia,
        timestep=timestep,
        lhs0=lhs0,
        theta=1.0,
        nsteps=nsteps,
        constrain=constrain,
        arguments=arguments,
        tol=tol,
        maxiter=maxiter,
        solver=solver,
        backend=backend,
    )
