"""Example: Transient 1D heat equation using Crank-Nicolson (theta = 0.5).

Mathematical formulation
------------------------
Solve the 1D heat equation on Omega = [0, 1]:

    du/dt - d^2u/dx^2 = 0      in  Omega x (0, T]
    u(0, t) = u(1, t) = 0      (homogeneous Dirichlet)
    u(x, 0) = sin(pi x)        (initial condition)

The exact solution is:

    u(x, t) = exp(-pi^2 t) * sin(pi x)

Weak form (semidiscrete):

    M * du/dt + K * u = 0

where
    M_mn = int_Omega  N_m N_n   dV    (mass / inertia matrix)
    K_mn = int_Omega  grad N_m . grad N_n  dV   (stiffness / residual matrix)

Time discretization: generalized-theta scheme

    M (u^{n+1} - u^n) + dt * [ theta K u^{n+1} + (1 - theta) K u^n ] = 0

with theta = 0.5 (Crank-Nicolson, second-order accurate in time) and
theta = 1.0 (backward Euler, unconditionally stable).
"""

import numpy as np

from nablafem import Namespace, mesh, solver


def main() -> None:
    domain, geom = mesh.rectilinear([np.linspace(0.0, 1.0, 21)])

    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=1)
    ns.u = "basis_n ?lhs_n"
    ns.u0 = "sin(pi x_0)"

    # Initial L2 projection of u(x, 0) = sin(pi x) onto the FE space
    lhs0 = solver.optimize("lhs", domain.integral("(u - u0)^2 dV" @ ns, degree=4))
    cons = solver.optimize(
        "lhs",
        domain.boundary["left,right"].integral("u^2 dS" @ ns, degree=2),
        droptol=1e-15,
    )

    inertia = domain.integral("basis_n u dV" @ ns, degree=2)
    residual = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)

    dt = 0.005
    nsteps = 10
    history = []
    times = []
    for step, sol in enumerate(
        solver.theta_method(
            "lhs", residual, inertia, timestep=dt, lhs0=lhs0, theta=0.5, nsteps=nsteps, constrain=cons
        ),
        start=1,
    ):
        t = step * dt
        exact_amp = np.exp(-(np.pi ** 2) * t)
        err = np.sqrt(domain.integrate(f"(u - {exact_amp} u0)^2 dV" @ ns, degree=4, lhs=sol))
        if step in (1, 5, 10):
            print(f"step {step:2d} (t={t:.3f}): L2 error = {err:.3e}, max(u) = {np.max(sol):.6f}")
        history.append(sol.copy())
        times.append(t)

    # --- Visualization: solution profiles at selected time steps ---
    try:
        import matplotlib.pyplot as plt

        # Sample the numerical field on a fine 1D grid
        n_grid = 200
        xs = np.linspace(0.0, 1.0, n_grid)

        # Build a fine 1D probe domain to evaluate the solution at arbitrary x points
        # using the vertex values from the 1D FE mesh.
        # Since our mesh is structured 1D with 20 elements, we can interpolate
        # from vertex values directly.
        # Extract vertex coordinates and solution values at vertices by
        # evaluating at the nodes of the 1D mesh.
        from scipy.interpolate import interp1d

        # Get mesh vertex coordinates from the 1D rectilinear topology
        pts, _, _ = domain.vertices_and_cells()
        x_nodes = pts[:, 0]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        cmap = plt.get_cmap("coolwarm")

        # Plot initial condition (analytical)
        ax.plot(xs, np.sin(np.pi * xs), "k--", lw=1.5, alpha=0.6, label="initial (analytical)")

        # Plot numerical solution at each recorded time step
        for idx, (sol, t) in enumerate(zip(history, times)):
            # Evaluate the 1D solution at mesh vertices:
            # For Q1 1D basis, vertex values equal the DOF values (if DOFs ordered by node).
            # Simpler: evaluate via a fine uniform sample over the same domain.
            samp = domain.sample(scheme="uniform", degree=1)
            vals = samp.eval(ns.u, arguments={"lhs": sol})
            coords = samp.eval(geom)[:, 0]
            # Uniform sample gives 2 points per element (endpoints shared -> duplicates)
            # Deduplicate:
            order = np.argsort(coords)
            coords_s = coords[order]
            vals_s = vals[order]
            # Average duplicates
            unique_x, inv = np.unique(np.round(coords_s * 1e8), return_inverse=True)
            x_u = unique_x / 1e8
            vals_u = np.zeros_like(unique_x, dtype=float)
            counts = np.zeros_like(unique_x, dtype=int)
            np.add.at(vals_u, inv, vals_s)
            np.add.at(counts, inv, 1)
            vals_u /= counts

            # Interpolate to fine grid for smooth line
            f = interp1d(x_u, vals_u, kind="cubic", bounds_error=False, fill_value=0.0)
            ax.plot(xs, f(xs), color=cmap(idx / max(1, len(history) - 1)), lw=1.8,
                    label=f"t = {t:.3f}")

        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("x")
        ax.set_ylabel("u(x, t)")
        ax.set_title("Transient heat equation — Crank-Nicolson profiles")
        ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not installed — skipping visualization")


if __name__ == "__main__":
    main()