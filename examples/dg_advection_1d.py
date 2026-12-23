"""Example: 1D discontinuous Galerkin (DG) steady advection-diffusion (SIP + upwind)."""

import numpy as np

from nablafem import Namespace, mesh, solver


def main() -> None:
    # --- Mesh ---
    nx = 30
    domain, geom = mesh.rectilinear([np.linspace(0.0, 1.0, nx + 1)])

    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"), normal="n")
    ns.basis = domain.basis("discont", degree=1)
    ns.u = "basis_n ?lhs_n"

    # --- Physical parameters ---
    beta = 1.0
    eps = 0.05
    sigma = 40.0
    h = 1.0 / nx

    ns.beta = beta
    ns.eps = eps
    ns.sigma = sigma
    ns.h = h

    # --- Bulk term ---
    bulk = domain.integral(
        "eps basis_n,i u_,i dV - beta u basis_n,0 dV" @ ns, degree=2
    )

    # --- Interior interface terms (SIP + upwind) ---
    iface = domain.interfaces.integral(
        "-eps mean(u_,i) n_i jump(basis_n) dS"
        " - eps mean(basis_n,i) n_i jump(u) dS"
        " + (sigma / h) jump(u) jump(basis_n) dS"
        " + beta (mean(u) + 0.5 jump(u)) jump(basis_n) n_0 dS" @ ns,
        degree=2,
    )

    # --- Nitsche boundary lifting ---
    bdy_left = domain.boundary["left"].integral(
        "-eps (u_,0) n_0 basis_n dS"
        " - eps (basis_n,0) n_0 (u - 0) dS"
        " + (sigma / h) (u - 0) basis_n dS"
        " + beta (u - 0) basis_n n_0 dS" @ ns,
        degree=2,
    )
    bdy_right = domain.boundary["right"].integral(
        "-eps (u_,0) n_0 basis_n dS"
        " - eps (basis_n,0) n_0 (u - 1) dS"
        " + (sigma / h) (u - 1) basis_n dS" @ ns,
        degree=2,
    )

    res = bulk + iface + bdy_left + bdy_right
    lhs = solver.solve_linear("lhs", res)

    # --- Exact solution ---
    def u_exact(x):
        return (np.exp(beta * x / eps) - 1.0) / (np.exp(beta / eps) - 1.0)

    # --- L2 error ---
    l2_err = np.sqrt(
        domain.integrate(
            f"(u - (exp({beta} x_0 / {eps}) - 1) / (exp({beta / eps}) - 1))^2 dV"
            @ ns,
            degree=4,
            lhs=lhs,
        )
    )
    print(f"DG DOFs: {len(lhs)}")
    print(f"L2 error: {l2_err:.3e}")

    # --- Visualization ---
    try:
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        sample = domain.sample(scheme="uniform", degree=3)
        coords = sample.eval(geom)[:, 0]
        vals = sample.eval(ns.u, arguments={"lhs": lhs})
        n_per = 4  # uniform_hypercube with degree=3 -> 4 points per element

        fig = plt.figure(figsize=(11, 5.0))
        gs = GridSpec(1, 2, width_ratios=[1.4, 1.0], figure=fig)
        ax_main = fig.add_subplot(gs[0, 0])
        ax_zoom = fig.add_subplot(gs[0, 1])

        xs_fine = np.linspace(0.0, 1.0, 600)
        ex_vals = u_exact(xs_fine)
        node_idx = np.arange(0, len(coords), n_per - 1)

        for ax in (ax_main, ax_zoom):
            # DG numerical solution (blue, piecewise per element)
            for e in range(domain.nelems):
                i0 = e * n_per
                i1 = i0 + n_per
                ax.plot(coords[i0:i1], vals[i0:i1],
                        color="blue", lw=1.8)
            # DG nodes (green circles)
            ax.plot(coords[node_idx], vals[node_idx], "o",
                    color="green", ms=4.0, mfc="white", mew=1.4)
            # Exact (red dashed)
            ax.plot(xs_fine, ex_vals, "r--", lw=1.5, alpha=0.9)
            ax.grid(True, alpha=0.3)

        # Legend handles
        ax_main.plot([], [], color="blue", lw=1.8, label="DG numerical")
        ax_main.plot([], [], "o", color="green", ms=4.0, mfc="white", mew=1.4,
                     label="DG nodes")
        ax_main.plot([], [], "r--", lw=1.5, label="exact")

        ax_main.set_xlim(0.0, 1.0)
        ax_main.set_ylim(-0.02, 1.05)
        ax_main.set_xlabel("x")
        ax_main.set_ylabel("u(x)")
        ax_main.set_title("1D DG advection-diffusion (SIP + upwind)")
        ax_main.legend(loc="upper left", framealpha=0.9, fontsize=9)

        ax_zoom.set_xlim(0.85, 1.0)
        ax_zoom.set_ylim(-0.02, 1.05)
        ax_zoom.set_xlabel("x")
        ax_zoom.set_title("Zoom: boundary layer near x = 1")
        ax_zoom.tick_params(labelsize=8)

        fig.suptitle(
            f"nablafem 1D DG  |  DOFs = {len(lhs)},  L² error = {l2_err:.2e},  "
            f"β = {beta}, ε = {eps}, σ = {sigma}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
    except ImportError:
        print("matplotlib not installed — skipping visualization")


if __name__ == "__main__":
    main()