"""Comprehensive PDE & solver verification tests (Poisson, Elasticity, Nonlinear, Time-dependent, B-splines, VTU export)."""

import numpy as np
import pytest

from nablafem import Namespace, export, function as fn, matrix, mesh, solver


def test_poisson_2d_exact_quadratic_v1_and_v2_syntax():
    """Verify exact recovery of u(x,y) = x^2 + 2 y^2 (with -Delta u = -6) on Q2 mesh."""
    domain, geom = mesh.unitsquare(4, 4)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=2)
    ns.u = "basis_n ?lhs_n"
    ns.uexact = "x_0^2 + 2 x_1^2"
    ns.f = "-6"

    # Dirichlet L2 boundary projection
    sqr = domain.boundary["left,right,bottom,top"].integral("(u - uexact)^2 dS" @ ns, degree=4)
    cons = solver.optimize("lhs", sqr, droptol=1e-15)

    # Weak form using v1 comma notation
    res_v1 = domain.integral("basis_n,i u_,i dV - f basis_n dV" @ ns, degree=4)
    lhs_v1 = solver.solve_linear("lhs", res_v1, constrain=cons)

    # Weak form using v2 nabla notation
    res_v2 = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
    lhs_v2 = solver.solve_linear("lhs", res_v2, constrain=cons)

    assert np.allclose(lhs_v1, lhs_v2, atol=1e-12)
    err_l2 = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=4, lhs=lhs_v1))
    assert err_l2 < 1e-11


def test_poisson_2d_energy_minimization_ad_hessian():
    """Solve -Delta u = f by differentiating scalar energy functional E(u) twice via AD."""
    domain, geom = mesh.unitsquare(6, 6)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=2)
    ns.u = "basis_n ?lhs_n"
    ns.uexact = "sin(pi x_0) sin(pi x_1)"
    ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

    cons = solver.optimize(
        "lhs",
        domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4),
        droptol=1e-15,
    )
    energy = domain.integral("(0.5 u_,i u_,i - f u) dV" @ ns, degree=6)
    lhs = solver.optimize("lhs", energy, constrain=cons)

    err_l2 = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=6, lhs=lhs))
    assert err_l2 < 1e-3


def test_poisson_2d_bspline_iga():
    """Verify C^1 quadratic B-spline (IGA) Poisson solve matches exact solution."""
    domain, geom = mesh.unitsquare(5, 5)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("spline", degree=2)
    # 5 elems + degree 2 with C^1 continuity -> 7 basis functions per axis -> 49 total
    assert ns.basis.shape == (49,)
    ns.u = "basis_n ?lhs_n"
    ns.uexact = "x_0 (1 - x_0) x_1 (1 - x_1)"
    ns.f = "2 (x_0 (1 - x_0) + x_1 (1 - x_1))"

    cons = solver.optimize(
        "lhs",
        domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4),
        droptol=1e-15,
    )
    res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
    lhs = solver.solve_linear("lhs", res, constrain=cons)
    err_l2 = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=6, lhs=lhs))
    assert err_l2 < 2e-3


def test_poisson_3d_tetrahedra_and_cg_solver():
    """Solve 3D Poisson on tetrahedra using SciPy preconditioned CG solver."""
    domain, geom = mesh.tetrahedra(2, 2, 2)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=1)
    ns.u = "basis_n ?lhs_n"
    # Linear exact solution u = x + 2y + 3z
    ns.uexact = "x_0 + 2 x_1 + 3 x_2"

    cons = solver.optimize(
        "lhs",
        domain.boundary.integral("(u - uexact)^2 dS" @ ns, degree=2),
        droptol=1e-15,
    )
    res = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)
    lhs = solver.solve_linear("lhs", res, constrain=cons, solver="cg", rtol=1e-12, atol=1e-12)
    err = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=2, lhs=lhs))
    assert err < 1e-10


def test_nonlinear_poisson_newton_ad():
    """Solve nonlinear diffusion -div((1 + u^2) grad(u)) = f using Newton + exact AD."""
    domain, geom = mesh.rectilinear([np.linspace(0, 1, 9)])
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=2)
    ns.u = "basis_n ?lhs_n"
    # Exact solution u(x) = x(1 - x) -> u' = 1 - 2x, u'' = -2
    # -d/dx((1 + u^2) u') = -2 u (u')^2 - (1 + u^2) u''
    ns.uexact = "x_0 (1 - x_0)"
    ns.du = "1 - 2 x_0"
    ns.f = "-2 uexact du^2 + 2 (1 + uexact^2)"

    cons = solver.optimize(
        "lhs",
        domain.boundary["left,right"].integral("u^2 dS" @ ns, degree=2),
        droptol=1e-15,
    )
    res = domain.integral("basis_n,i (1 + u^2) u_,i dV - f basis_n dV" @ ns, degree=6)
    lhs = solver.newton("lhs", res, constrain=cons, tol=1e-11)
    err = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=6, lhs=lhs))
    assert err < 1e-10


def test_linear_elasticity_2d_patch_test():
    """Verify 2D plane-strain linear elasticity uniaxial tension patch test."""
    domain, geom = mesh.unitsquare(4, 3)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.ubasis = domain.basis("std", degree=1).vector(2)
    ns.u_i = "ubasis_ni ?lhs_n"
    ns.lam = 1.0
    ns.mu = 0.5
    # Strain eps_ij = 0.5 * (u_i,j + u_j,i)
    ns.eps_ij = "0.5 (u_i,j + u_j,i)"
    ns.stress_ij = "lam eps_kk delta_ij + 2 mu eps_ij"
    # Traction on right boundary corresponding to eps_xx = 0.1, eps_yy = 0 -> sigma_xx = (lam + 2 mu) * 0.1 = 0.2
    ns.traction = np.array([0.2, 0.0])

    # Pin u_x = 0 on left, u_y = 0 on bottom (and top free or u_y = 0 for uniaxial strain)
    sqr_x = domain.boundary["left"].integral("u_0^2 dS" @ ns, degree=2)
    sqr_y = domain.boundary["bottom,top"].integral("u_1^2 dS" @ ns, degree=2)
    cons = solver.optimize("lhs", sqr_x + sqr_y, droptol=1e-15)

    res = (
        domain.integral("ubasis_ni,j stress_ij dV" @ ns, degree=2)
        - domain.boundary["right"].integral("ubasis_ni traction_i dS" @ ns, degree=2)
    )
    lhs = solver.solve_linear("lhs", res, constrain=cons)
    # Exact displacement: u_x = 0.1 * x, u_y = 0
    err = np.sqrt(domain.integrate("(u_0 - 0.1 x_0)^2 + u_1^2 dV" @ ns, degree=2, lhs=lhs))
    assert err < 1e-12


def test_transient_heat_equation_theta_method():
    """Verify 1D heat equation u_t = u_xx with u(x,0) = sin(pi x) decays as exp(-pi^2 t)."""
    domain, geom = mesh.rectilinear([np.linspace(0, 1, 17)])
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=1)
    ns.u = "basis_n ?lhs_n"
    ns.u0 = "sin(pi x_0)"

    lhs0 = solver.optimize("lhs", domain.integral("(u - u0)^2 dV" @ ns, degree=4))
    cons = solver.optimize("lhs", domain.boundary["left,right"].integral("u^2 dS" @ ns, degree=2), droptol=1e-15)

    inertia = domain.integral("basis_n u dV" @ ns, degree=2)
    residual = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)

    dt = 0.005
    nsteps = 10
    T = dt * nsteps
    for sol in solver.theta_method("lhs", residual, inertia, timestep=dt, lhs0=lhs0, theta=0.5, nsteps=nsteps, constrain=cons):
        last = sol

    exact_factor = np.exp(-(np.pi ** 2) * T)
    err = np.sqrt(domain.integrate(f"(u - {exact_factor} u0)^2 dV" @ ns, degree=4, lhs=last))
    assert err < 2e-3


def test_numpy_backend_and_vtu_export(tmp_path):
    """Verify pluggable NumPy backend and ParaView VTU/CSV export."""
    domain, geom = mesh.unitsquare(3, 3)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=1)
    ns.u = "basis_n ?lhs_n"
    cons = solver.optimize("lhs", domain.boundary["left,right"].integral("(u - x_0)^2 dS" @ ns, degree=2), droptol=1e-15)
    res = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)

    lhs_sp = solver.solve_linear("lhs", res, constrain=cons, backend="scipy")
    lhs_np = solver.solve_linear("lhs", res, constrain=cons, backend="numpy")
    assert np.allclose(lhs_sp, lhs_np, atol=1e-12)

    vtu_path = export.to_vtu(
        tmp_path / "out.vtu",
        domain,
        point_data={"u": ns.u, "grad_u": fn.grad(ns.u, geom)},
        arguments={"lhs": lhs_sp},
        cell_data={"elem_id": np.arange(domain.nelems)},
    )
    txt = vtu_path.read_text()
    assert "<VTKFile" in txt and 'Name="u"' in txt and 'Name="grad_u"' in txt

    csv_path = export.save_csv(tmp_path / "sol.csv", {"dof": np.arange(len(lhs_sp)), "u": lhs_sp})
    assert "dof,u" in csv_path.read_text()


def test_higher_order_triangle_poisson():
    """Verify P2 Lagrange triangles recover quadratic solution to machine precision."""
    domain, geom = mesh.triangles(3, 3)
    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=2)
    ns.u = "basis_n ?lhs_n"
    ns.uexact = "x_0^2 + x_0 x_1 - x_1^2"
    # -Delta u = -(2 - 2) = 0 -> Laplace equation!
    cons = solver.optimize(
        "lhs",
        domain.boundary.integral("(u - uexact)^2 dS" @ ns, degree=4),
        droptol=1e-15,
    )
    res = domain.integral("basis_n,i u_,i dV" @ ns, degree=4)
    lhs = solver.solve_linear("lhs", res, constrain=cons)
    err = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=4, lhs=lhs))
    assert err < 1e-11
