# Tutorials

All examples below can be run directly with `PYTHONPATH=src python3 <script.py>` from the `nablafem` repository root.

## 1. 2D Poisson Equation (v1 & v2 Weak Forms)

Solve $-\Delta u = f$ on $[0, 1]^2$ with exact solution $u(x, y) = x^2 + 2y^2$ ($f = -6$) using Q2 Lagrange elements:

```python
import numpy as np
from nablafem import Namespace, mesh, solver

domain, geom = mesh.unitsquare(4, 4)

ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=2)
ns.u = "basis_n ?lhs_n"
ns.uexact = "x_0^2 + 2 x_1^2"
ns.f = "-6"

# Dirichlet BC via boundary L2 projection
sqr = domain.boundary["left,right,bottom,top"].integral("(u - uexact)^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)

# v1 comma-derivative style
res_v1 = domain.integral("basis_n,i u_,i dV - f basis_n dV" @ ns, degree=4)
# Equivalent v2 nabla style
res_v2 = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)

lhs = solver.solve_linear("lhs", res_v2, constrain=cons)
l2_err = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=4, lhs=lhs))
print(f"L2 error: {l2_err:.3e}")
```

## 2. Energy Functional Minimization (Double AD Hessian)

Instead of writing the weak form by hand, write the scalar energy functional $\Pi(u) = \int_\Omega \left(\tfrac{1}{2}|\nabla u|^2 - f u\right) dV$ and let `solver.optimize` differentiate it twice:

```python
import numpy as np
from nablafem import Namespace, mesh, solver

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
```

## 3. Nonlinear Regularized p-Laplacian (Newton-Raphson + AD)

Minimize $E(u) = \int_\Omega \left[\tfrac{1}{p}(|\nabla u|^2 + \varepsilon)^{p/2} - f u\right] dV$ with $p = 3$ (see [examples/nonlinear_plaplacian.py](../examples/nonlinear_plaplacian.py)):

```python
import numpy as np
from nablafem import Namespace, mesh, solver

domain, geom = mesh.unitsquare(8, 8)
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=1)
ns.u = "basis_n ?lhs_n"
ns.f = "1.0"

cons = solver.optimize(
    "lhs",
    domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=2),
    droptol=1e-15,
)
p, eps = 3.0, 1e-4
energy = domain.integral(f"(1 / {p}) (u_,i u_,i + {eps})^({p / 2}) dV - f u dV" @ ns, degree=4)
res = energy.derivative("lhs")
lhs = solver.newton("lhs", res, constrain=cons, tol=1e-10, verbose=True)
print(f"max(u) = {np.max(lhs):.6f}")
```

## 4. 2D Plane-Strain Linear Elasticity

Use `.vector(2)` to create a vector displacement basis and indexed LHS definitions for strain and stress:

```python
import numpy as np
from nablafem import Namespace, mesh, solver

domain, geom = mesh.unitsquare(4, 3)
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.ubasis = domain.basis("std", degree=1).vector(2)
ns.u_i = "ubasis_ni ?lhs_n"
ns.lam = 1.0
ns.mu = 0.5
ns.eps_ij = "0.5 (u_i,j + u_j,i)"
ns.stress_ij = "lam eps_kk delta_ij + 2 mu eps_ij"
ns.traction = np.array([0.2, 0.0])

sqr_x = domain.boundary["left"].integral("u_0^2 dS" @ ns, degree=2)
sqr_y = domain.boundary["bottom,top"].integral("u_1^2 dS" @ ns, degree=2)
cons = solver.optimize("lhs", sqr_x + sqr_y, droptol=1e-15)

res = (
    domain.integral("ubasis_ni,j stress_ij dV" @ ns, degree=2)
    - domain.boundary["right"].integral("ubasis_ni traction_i dS" @ ns, degree=2)
)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

## 5. Isogeometric Analysis with $C^1$ B-Splines

Switch `'std'` to `'spline'` on any `RectilinearTopology`:

```python
from nablafem import Namespace, mesh, solver

domain, geom = mesh.unitsquare(5, 5)
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("spline", degree=2)  # C^1 continuity by default
ns.u = "basis_n ?lhs_n"
ns.f = "2 (x_0 (1 - x_0) + x_1 (1 - x_1))"

cons = solver.optimize(
    "lhs",
    domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4),
    droptol=1e-15,
)
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

## 6. Transient Heat Equation (Crank-Nicolson)

Advance $\partial_t u - \Delta u = 0$ with `solver.theta_method` (`theta=0.5` for Crank-Nicolson, `theta=1.0` or `solver.impliciteuler` for backward Euler):

```python
import numpy as np
from nablafem import Namespace, mesh, solver

domain, geom = mesh.rectilinear([np.linspace(0, 1, 17)])
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=1)
ns.u = "basis_n ?lhs_n"
ns.u0 = "sin(pi x_0)"

lhs0 = solver.optimize("lhs", domain.integral("(u - u0)^2 dV" @ ns, degree=4))
cons = solver.optimize(
    "lhs",
    domain.boundary["left,right"].integral("u^2 dS" @ ns, degree=2),
    droptol=1e-15,
)
inertia = domain.integral("basis_n u dV" @ ns, degree=2)
residual = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)

for step, sol in enumerate(
    solver.theta_method("lhs", residual, inertia, timestep=0.005, lhs0=lhs0, theta=0.5, nsteps=10, constrain=cons),
    start=1,
):
    print(f"step {step:2d}: max(u) = {np.max(sol):.6f}")
```

## 7. Gmsh Import & ParaView VTU Export

```python
from nablafem import Namespace, export, function as fn, mesh, solver

domain, geom = mesh.gmsh("mesh.msh")  # Supports ASCII .msh v2.2 and v4.1
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=1)
ns.u = "basis_n ?lhs_n"

# Physical curve/surface names from Gmsh become boundary groups
cons = solver.optimize("lhs", domain.boundary["left"].integral("u^2 dS" @ ns, degree=2), droptol=1e-15)
res = domain.integral("basis_n,i u_,i dV - basis_n dV" @ ns, degree=2)
lhs = solver.solve_linear("lhs", res, constrain=cons)

export.to_vtu("solution.vtu", domain, point_data={"u": ns.u, "grad_u": fn.grad(ns.u, geom)}, arguments={"lhs": lhs})
export.save_csv("dofs.csv", {"dof": range(len(lhs)), "u": lhs})
```

## 8. Visualization with matplotlib

Optional plots via `nablafem.visualize`:

```python
import matplotlib.pyplot as plt
from nablafem import Namespace, mesh, solver, visualize

domain, geom = mesh.unitsquare(12, 12)
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=2)
ns.u = "basis_n ?lhs_n"
ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

sqr = domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
lhs = solver.solve_linear("lhs", res, constrain=cons)

fig, ax = plt.subplots()
visualize.plot_mesh(domain, ax=ax, alpha=0.4)
visualize.plot_boundary_groups(domain, ax=ax)
plt.show()
```

See [`EXAMPLES.md`](../EXAMPLES.md) for full gallery with figures and mathematical formulations.