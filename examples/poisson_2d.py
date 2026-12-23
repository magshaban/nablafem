"""Example: 2D Poisson equation on a triangular mesh with Dirichlet BCs, VTU export, and tripcolor + tricontour visualization."""

from pathlib import Path
import numpy as np

from nablafem import Namespace, export, function as fn, mesh, solver


def main() -> None:
    # --- Triangular mesh discretization ---
    nx, ny = 16, 16
    domain, geom = mesh.triangles(nx, ny)

    ns = Namespace()
    ns.x = geom
    ns.define_for("x", jacobians=("dV", "dS"))
    ns.basis = domain.basis("std", degree=2)  # P2 Lagrange on triangles
    ns.u = "basis_n ?lhs_n"
    ns.uexact = "sin(pi x_0) sin(pi x_1)"
    ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

    # Project homogeneous Dirichlet BC u = 0 on the whole exterior boundary
    sqr = domain.boundary.integral("u^2 dS" @ ns, degree=4)
    cons = solver.optimize("lhs", sqr, droptol=1e-15)

    # Weak form: ∇u · ∇v dV = f v dV
    res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
    lhs = solver.solve_linear("lhs", res, constrain=cons)

    l2_err = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=6, lhs=lhs))
    h1_err = np.sqrt(
        domain.integrate("(u_,i - uexact_,i) (u_,i - uexact_,i) dV" @ ns, degree=6, lhs=lhs)
    )
    print(f"L2 error: {l2_err:.3e}")
    print(f"H1 error: {h1_err:.3e}")

    # --- Export VTU ---
    out = Path(__file__).parent / "poisson_2d.vtu"
    export.to_vtu(
        out,
        domain,
        point_data={"u": ns.u, "grad_u": fn.grad(ns.u, geom)},
        arguments={"lhs": lhs},
    )
    print(f"Exported ParaView file: {out}")

    # --- Triangular mesh + smooth tripcolor/tricontour visualization ---
    try:
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        from matplotlib.collections import PolyCollection
        from nablafem import visualize

        # Corner vertices and triangle connectivity of the FEM mesh
        pts, cells, _ = domain.vertices_and_cells()

        # Evaluate solution on a clean structured grid via per-element sampling
        # and deduplication (P2 triangle sample -> clean scattered points).
        n_sample_deg = 4
        sample = domain.sample(scheme="uniform", degree=n_sample_deg)
        u_vals = sample.eval(ns.u, arguments={"lhs": lhs})
        c_coords = sample.eval(geom)

        # Deduplicate sample points by rounded coordinates
        scale = 1e8
        keys = np.round(c_coords * scale).astype(np.int64)
        _, unique_idx = np.unique(keys, axis=0, return_index=True)
        u_unique = u_vals[unique_idx]
        xy_unique = c_coords[unique_idx]

        # Build Delaunay triangulation on unique points
        tri_field = mtri.Triangulation(xy_unique[:, 0], xy_unique[:, 1])
        tri_field.set_mask(
            (xy_unique[tri_field.triangles, 0].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 0].mean(axis=1) > 1.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) < 0.0)
            | (xy_unique[tri_field.triangles, 1].mean(axis=1) > 1.0)
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

        # Left: triangular FEM mesh wireframe + boundary groups
        polys = [pts[c] for c in cells]
        pc = PolyCollection(polys, facecolors="none", edgecolors="k", linewidths=0.4, alpha=0.7)
        ax1.add_collection(pc)
        # Plot the exterior boundary edges from all groups
        for gname in domain.boundary.groups:
            sub = domain.boundary[gname]
            for e in range(sub.nelems):
                ref = sub.element_ref(e)
                xi = ref.vertices if ref.ndims == 0 else np.linspace(0.0, 1.0, 2)[:, None]
                x, _, _, _ = sub._eval_geom(e, xi)
                ax1.plot(x[:, 0], x[:, 1], lw=1.5)
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.02)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        ax1.set_title("Triangular mesh & exterior boundary")
        ax1.set_aspect("equal")

        # Right: smooth tripcolor + tricontour
        tpc = ax2.tripcolor(tri_field, u_unique, cmap="viridis", shading="gouraud")
        ax2.tricontour(
            tri_field,
            u_unique,
            levels=12,
            colors="k",
            linewidths=0.6,
            alpha=0.55,
            antialiased=True,
        )
        cb = plt.colorbar(tpc, ax=ax2, fraction=0.046, pad=0.04)
        cb.set_label("u(x, y)", fontsize=11)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_title("Poisson solution u(x, y)")
        ax2.set_aspect("equal")

        fig.suptitle(
            f"nablafem 2D Poisson (triangles)  |  L² error = {l2_err:.2e}, H¹ error = {h1_err:.2e}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not installed — skipping visualization")


if __name__ == "__main__":
    main()