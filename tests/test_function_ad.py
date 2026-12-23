"""Tests for symbolic automatic differentiation, calculus operators, and expression parser."""

import numpy as np
import pytest

from nablafem import Namespace, function as fn, mesh


def test_ad_matches_finite_differences_nonlinear_expr():
    domain, geom = mesh.unitsquare(2, 2)
    b = domain.basis("std", degree=1)
    n = b.shape[0]
    u_arg = fn.argument("u", (n,))
    u = fn.dotarg(b, u_arg)
    gu = fn.grad(u, geom)

    # Rich nonlinear energy density combining trig, exp, sqrt, div, pow
    e_expr = (
        fn.sin(u) * fn.exp(0.3 * u)
        + fn.sqrt(1.0 + fn.inner(gu, gu))
        + fn.tanh(u ** 2 + 0.1)
        + 1.0 / (2.0 + fn.cos(u))
    )
    J_expr = domain.integral(e_expr * fn.JacobianExpr(), degree=4)
    g_expr = J_expr.derivative("u")
    H_expr = g_expr.derivative("u")

    rng = np.random.default_rng(7)
    u0 = rng.uniform(-0.5, 0.5, size=n)

    grad_ad = np.asarray(g_expr.eval(u=u0))
    hess_ad = H_expr.eval(u=u0).toarray()

    # Check gradient vs central FD
    eps = 1e-6
    grad_fd = np.zeros(n)
    for i in range(n):
        du = np.zeros(n)
        du[i] = eps
        grad_fd[i] = (J_expr.eval(u=u0 + du) - J_expr.eval(u=u0 - du)) / (2 * eps)
    assert np.allclose(grad_ad, grad_fd, rtol=1e-6, atol=1e-7)

    # Check Hessian vs central FD of gradient (and symmetry!)
    assert np.allclose(hess_ad, hess_ad.T, atol=1e-12)
    hess_fd = np.zeros((n, n))
    for j in range(n):
        du = np.zeros(n)
        du[j] = eps
        hess_fd[:, j] = (g_expr.eval(u=u0 + du) - g_expr.eval(u=u0 - du)) / (2 * eps)
    assert np.allclose(hess_ad, hess_fd, rtol=1e-5, atol=1e-6)


def test_vector_calculus_curl_div_symgrad():
    domain, geom = mesh.unitsquare(2, 2)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))

    # 2D vector field v = (-x_1, x_0) -> div(v) = 0, curl(v) = 2
    v = fn.stack([-geom[1], geom[0]])
    div_v = domain.integrate(fn.div(v, geom) * fn.JacobianExpr(), degree=2)
    curl_v = domain.integrate(fn.curl(v, geom) * fn.JacobianExpr(), degree=2)
    assert np.isclose(div_v, 0.0, atol=1e-13)
    assert np.isclose(curl_v, 2.0, atol=1e-13)

    # Rigid body rotation has zero symmetric gradient
    sym_v = fn.inner(fn.symgrad(v, geom), fn.symgrad(v, geom))
    assert np.isclose(domain.integrate(sym_v * fn.JacobianExpr(), degree=2), 0.0, atol=1e-13)


def test_coupled_multi_argument_jacobian():
    """Verify off-diagonal block derivatives in a coupled 2-field system (u, p)."""
    domain, geom = mesh.unitsquare(2, 2)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.ub = domain.basis("std", degree=1)
    ns.pb = domain.basis("std", degree=1)
    ns.u = "ub_n ?u_n"
    ns.p = "pb_m ?p_m"

    res_u = domain.integral("ub_n,i u_,i dV - ub_n p dV" @ ns, degree=2)
    K_up = res_u.derivative("p").eval(u=np.zeros(ns.ub.shape[0]), p=np.zeros(ns.pb.shape[0])).toarray()
    expected = -domain.integrate("ub_n pb_m dV" @ ns, degree=2).toarray()
    assert np.allclose(K_up, expected, atol=1e-13)
