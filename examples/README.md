# nablafem Examples & Gallery

This document presents the worked examples included in `examples/` together with their mathematical formulations, numerical results, and generated figures (stored in `../figs/`).

---

## Table of Contents

1. [2D Poisson (triangular mesh)](#1-2d-poisson-triangular-mesh)
2. [2D Linear Elasticity (uniaxial tension)](#2-2d-linear-elasticity-uniaxial-tension)
3. [Nonlinear p-Laplacian](#3-nonlinear-p-laplacian)
4. [B-spline IGA Poisson](#4-b-spline-iga-poisson)
5. [Transient 1D Heat Equation](#5-transient-1d-heat-equation)
6. [1D DG Advection–Diffusion](#6-1d-dg-advectiondiffusion)

---

## 1. 2D Poisson (triangular mesh)

**File:** `examples/poisson_2d.py`
**Features:** P2 Lagrange triangles, Dirichlet $L^2$ projection, ∇ notation, VTU export, smooth field visualization.

### Mathematical formulation

Solve

$$-\Delta u = f \quad \text{in } \Omega = [0,1]^2, \qquad u = 0 \quad \text{on } \partial\Omega,$$

with manufactured solution

$$u_{\text{ex}}(x,y) = \sin(\pi x)\sin(\pi y), \qquad f(x,y) = 2\pi^2 \sin(\pi x)\sin(\pi y).$$

Weak form:

$$\int_\Omega \nabla u \cdot \nabla v \, dV = \int_\Omega f v \, dV \qquad \forall v \in V_0.$$

Dirichlet BCs are imposed via boundary $L^2$ projection with `droptol = 1e-15`; the linear system is reduced to the free DOFs:

$$A_{ff}\,u_f = b_f - A_{fc}\,u_c.$$

### Code excerpt

```python
domain, geom = mesh.triangles(16, 16)
ns.basis = domain.basis("std", degree=2)
ns.u = "basis_n ?lhs_n"
ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

sqr = domain.boundary.integral("u^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)

res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

### Results

```text
L2 error: 3.075e-05
H1 error: 3.191e-03
```

![2D Poisson solution and triangular mesh](../figs/poisson_2d.png)

---

## 2. 2D Linear Elasticity (uniaxial tension)

**File:** `examples/linear_elasticity_2d.py`
**Features:** vector Q1 basis, Lamé parameters, strain/stress, traction BC, VTU export, `coolwarm` field plot.

### Mathematical formulation

Plane-strain linear elasticity on $\Omega = [0,1]^2$:

$$-\nabla \cdot \sigma(u) = 0, \qquad \sigma_{ij} = \lambda \varepsilon_{kk}\delta_{ij} + 2\mu \varepsilon_{ij}, \qquad \varepsilon_{ij} = \tfrac12(u_{i,j} + u_{j,i}),$$

with Lamé parameters $\lambda = 1$, $\mu = 0.5$.

Boundary conditions (uniaxial tension patch test):

- $u_x = 0$ on the left edge ($x = 0$),
- $u_y = 0$ on bottom and top edges ($y = 0, 1$),
- $t = (0.2, 0)$ on the right edge ($x = 1$).

Weak form:

$$\int_\Omega \sigma_{ij}\, v_{i,j}\, dV - \int_{\Gamma_N} t_i\, v_i\, dS = 0.$$

Exact solution: $u_x = 0.1\,x$, $u_y = 0$.

### Code excerpt

```python
ns.ubasis = domain.basis("std", degree=1).vector(2)
ns.u_i = "ubasis_ni ?lhs_n"
ns.eps_ij = "0.5 (u_i,j + u_j,i)"
ns.stress_ij = "lam eps_kk delta_ij + 2 mu eps_ij"

res = (
    domain.integral("ubasis_ni,j stress_ij dV" @ ns, degree=2)
    - right.integral("ubasis_ni traction_i dS" @ ns, degree=2)
)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

### Results

```text
L2 displacement error: ~1e-15 (machine precision on the patch test)
```

![2D linear elasticity displacement magnitude](../figs/linear_elasticity_2d.png)

---

## 3. Nonlinear p-Laplacian

**File:** `examples/nonlinear_plaplacian.py`
**Features:** energy functional, symbolic AD (first + second variation), Newton–Raphson with Armijo line search.

### Mathematical formulation

Minimise the regularised $p$-Dirichlet energy on $\Omega = [0,1]^2$:

$$E(u) = \int_\Omega \left[\frac{1}{p}\big(|\nabla u|^2 + \varepsilon\big)^{p/2} - f u\right] dV, \qquad p = 3, \quad \varepsilon = 10^{-4}, \quad f = 1,$$

with $u = 0$ on $\partial\Omega$.

Euler–Lagrange weak form:

$$\int_\Omega \big(|\nabla u|^2 + \varepsilon\big)^{p/2 - 1} \nabla u \cdot \nabla v\, dV - \int_\Omega f v\, dV = 0.$$

Newton–Raphson loop:

$$J(u^{(k)})\,\delta u^{(k)} = -R(u^{(k)}), \qquad u^{(k+1)} = u^{(k)} + \alpha_k\,\delta u^{(k)},$$

where the tangent $J = \partial R / \partial u$ is computed **exactly** by symbolic automatic differentiation of the energy functional (double AD).

### Code excerpt

```python
energy = domain.integral(
    f"(1 / {p}) (u_,i u_,i + {eps})^({p / 2}) dV - f u dV" @ ns,
    degree=4,
)
res = energy.derivative("lhs")
lhs = solver.newton("lhs", res, constrain=cons, tol=1e-10, verbose=True)
```

### Results

```text
Converged! max(u) = ~0.1069
```

![p-Laplacian solution field on square mesh](../figs/nonlinear_plaplacian.png)

---

## 4. B-spline IGA Poisson

**File:** `examples/bspline_iga_poisson.py`
**Features:** clamped tensor-product B-splines (Cox–de Boor), configurable continuity $C^c$, IGA Poisson solve.

### Mathematical formulation

Solve Poisson on $\Omega = [0,1]^2$:

$$-\Delta u = f, \qquad u = 0 \text{ on } \partial\Omega,$$

with manufactured solution

$$u_{\text{ex}}(x,y) = x(1-x)\,y(1-y), \qquad f = 2\big[x(1-x) + y(1-y)\big].$$

The basis is **clamped quadratic B-splines** ($p = 2$, continuity $C^1$) constructed via the Cox–de Boor recursion:

$$B_{i,p}(x) = \frac{x - k_i}{k_{i+p} - k_i} B_{i,p-1}(x) + \frac{k_{i+p+1} - x}{k_{i+p+1} - k_{i+1}} B_{i+1,p-1}(x),$$

with knot multiplicity $m = p - c$ giving continuity $C^c$.

### Code excerpt

```python
ns.basis = domain.basis("spline", degree=2)  # C^1 continuity by default
ns.u = "basis_n ?lhs_n"
ns.uexact = "x_0 (1 - x_0) x_1 (1 - x_1)"
ns.f = "2 (x_0 (1 - x_0) + x_1 (1 - x_1))"

res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

### Results

```text
B-spline DOFs: 100
L2 error: 1.633e-17
```

![B-spline IGA Poisson solution](../figs/bspline_iga_poisson.png)

---

## 5. Transient 1D Heat Equation

**File:** `examples/transient_heat.py`
**Features:** Crank–Nicolson ($\theta = 0.5$), inertia + residual split, time-history visualization.

### Mathematical formulation

Solve on $\Omega = [0,1]$:

$$\partial_t u - \partial_{xx} u = 0, \qquad u(0,t) = u(1,t) = 0, \qquad u(x,0) = \sin(\pi x).$$

Exact solution:

$$u_{\text{ex}}(x,t) = e^{-\pi^2 t}\sin(\pi x).$$

Semi-discrete system:

$$M \dot u + K u = 0,$$

with $M_{mn} = \int N_m N_n\, dV$ and $K_{mn} = \int \nabla N_m \cdot \nabla N_n\, dV$.

Generalised-$\theta$ time discretization:

$$M(u^{n+1} - u^n) + \Delta t\big[\theta K u^{n+1} + (1-\theta) K u^n\big] = 0,$$

with $\theta = 0.5$ (Crank–Nicolson).

### Code excerpt

```python
inertia = domain.integral("basis_n u dV" @ ns, degree=2)
residual = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)

for step, sol in enumerate(
    solver.theta_method("lhs", residual, inertia, timestep=dt,
                        lhs0=lhs0, theta=0.5, nsteps=10, constrain=cons),
    start=1,
):
    ...
```

### Results

```text
step  1 (t=0.005): L2 error = 1.188e-03, max(u) = 0.951057
step  5 (t=0.025): L2 error = 1.126e-03, max(u) = 0.781286
step 10 (t=0.050): L2 error = 1.073e-03, max(u) = 0.610531
```

![Transient heat solution profiles](../figs/transient_heat.png)

---

## 6. 1D DG Advection–Diffusion

**File:** `examples/dg_advection_1d.py`
**Features:** discontinuous P1 basis (`'discont'`), SIP-DG interior penalty, upwind advection, `jump` / `mean` / `opposite` DG operators, Nitsche boundary lifting.

### Mathematical formulation

Steady convection–diffusion on $\Omega = [0,1]$:

$$\beta\,\partial_x u - \varepsilon\,\partial_{xx} u = 0, \qquad u(0) = 0,\quad u(1) = 1,$$

with $\beta = 1$, $\varepsilon = 0.05$.

Exact solution:

$$u_{\text{ex}}(x) = \frac{e^{\beta x / \varepsilon} - 1}{e^{\beta / \varepsilon} - 1}.$$

SIP-DG weak form on a discontinuous P1 space:

$$-\int_\Omega u\,\beta\,\partial_x v\,dV + \sum_K \int_K \varepsilon\,\nabla u \cdot \nabla v\,dV$$

$$- \sum_F \int_F \varepsilon\,\{\!\{\nabla u\}\!\!\}\cdot n\,[\![v]\!]\,dS - \sum_F \int_F \varepsilon\,\{\!\{\nabla v\}\!\!\}\cdot n\,[\![u]\!]\,dS$$

$$+ \sum_F \int_F \frac{\sigma}{h}\,[\![u]\!][\![v]\!]\,dS + \sum_F \int_F \beta\,\hat u^{\text{upw}}\,[\![v]\!]\,n\,dS + \text{Nitsche boundary lifting},$$

with jump, mean, and upwind flux

$$[\![w]\!] = w^+ - w^-, \qquad \{\!\{w\}\!\!\} = \tfrac12(w^+ + w^-), \qquad \hat u^{\text{upw}} = \{\!\{u\}\!\!\} + \tfrac12 \operatorname{sign}(\beta)\,[\![u]\!].$$

### Code excerpt

```python
iface = domain.interfaces.integral(
    "-eps mean(u_,i) n_i jump(basis_n) dS"
    " - eps mean(basis_n,i) n_i jump(u) dS"
    " + (sigma / h) jump(u) jump(basis_n) dS"
    " + beta (mean(u) + 0.5 jump(u)) jump(basis_n) n_0 dS" @ ns,
    degree=2,
)
```

### Results

```text
DG DOFs: 60
L2 error: ~3.6e-03
```

![1D DG advection–diffusion solution with boundary-layer zoom](../figs/dg_advection_1d.png)

---

## How to run the examples

From the repository root:

```bash
PYTHONPATH=src python3 examples/poisson_2d.py
PYTHONPATH=src python3 examples/linear_elasticity_2d.py
PYTHONPATH=src python3 examples/nonlinear_plaplacian.py
PYTHONPATH=src python3 examples/bspline_iga_poisson.py
PYTHONPATH=src python3 examples/transient_heat.py
PYTHONPATH=src python3 examples/dg_advection_1d.py
```