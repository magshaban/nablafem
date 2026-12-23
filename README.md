# nablafem

**A lightweight symbolic finite element library in Python for scientific computing with symbolic tensor graphs, Einstein-notation weak forms, and exact element-local automatic differentiation.**

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-numpy%20%7C%20scipy-green.svg)](#requirements)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](https://github.com/magshaban/nablafem/blob/main/LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-blueviolet.svg)](#running-tests)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](#citation--archiving)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25548687.svg)](https://doi.org/10.5281/zenodo.25548687)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0001--7362--9916-A6CE39.svg?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-7362-9916)
[![Technical Report](https://img.shields.io/badge/report-nablafem__paper.pdf-red.svg)](https://github.com/magshaban/nablafem/blob/main/nablafem_paper.pdf)

**Author:** Dr. Maged Shaban  
**Affiliations:**  
- School of Mathematics and Statistics, Technological University Dublin, Dublin, Ireland  
- Department of Mathematics, Faculty of Science, Fayoum University, Fayoum 63514, Egypt  
**ORCID:** [0000-0001-7362-9916](https://orcid.org/0000-0001-7362-9916)  
**Full technical report:** [`nablafem_paper.pdf`](https://github.com/magshaban/nablafem/blob/main/nablafem_paper.pdf)

<p align="center">
  <img src="https://raw.githubusercontent.com/magshaban/nablafem/main/figs/NablaFEM_Logo.png" alt="nablafem logo" width="260">
</p>

---

## Table of Contents

1. [What is nablafem?](#what-is-nablafem)
2. [Why nablafem?](#why-nablafem)
3. [Feature Overview](#feature-overview)
   - [Reference elements](#reference-elements)
   - [Complete list of basis families](#complete-list-of-basis-families)
   - [Quadrature](#quadrature)
   - [Meshes](#meshes)
   - [Solvers](#solvers)
   - [Export & visualization](#export--visualization)
   - [Physical units](#physical-units)
4. [Mathematical Foundation](#mathematical-foundation)
5. [Quick Start](#quick-start)
6. [Examples](#examples)
7. [Results & Figures](#results--figures)
8. [Installation](#installation)
9. [Advanced Usage](#advanced-usage)
10. [Architecture](#architecture)
11. [Performance & Parallel Computing](#performance--parallel-computing)
12. [Module Layout](#module-layout)
13. [Running Tests](#running-tests)
14. [Documentation](#documentation)
15. [Citation & Archiving](#citation--archiving)
16. [License](#license)

---

## What is nablafem?

`nablafem` turns weak forms written in **standard mathematical notation** into assembled sparse systems — without requiring you to write element loops, shape-function code, or hand-derived Jacobians.

You describe the problem symbolically:

```python
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

…and `nablafem` handles:

- **Symbolic tensor graph** — expressions are `TensorExpr` nodes with static shapes.
- **Exact automatic differentiation** — residuals, tangents, and Hessians are derived symbolically, not by finite differences.
- **Element-local sparse DOF tracking** — assembly never materialises global dense intermediates.
- **Multi-domain integration** — bulk (`dV`), boundary (`dS`), and interior interfaces combine with `+`, `-`, and `.derivative()`.
- **Pluggable linear algebra** — SciPy CSR (`spsolve`, `cg`, `gmres`) or NumPy dense backends.

It depends only on `numpy` and `scipy`, and is designed to be **read end-to-end in an afternoon** — small enough to understand, complete enough to solve real problems.

For the full mathematical description, architecture, and benchmark results, see [`nablafem_paper.pdf`](https://github.com/magshaban/nablafem/blob/main/nablafem_paper.pdf).

---

## Why nablafem?

| | nablafem |
|---|---|
| **Weak forms as strings** | Einstein notation with both comma derivatives (`basis_n,i`) and nabla operators (`∇_i(basis_n)`) |
| **Symbolic AD** | First *and* second derivatives for energy functionals and coupled Jacobians |
| **Sparse by construction** | Element-local DOF indices propagate through every expression node |
| **Extensible to IGA** | B-spline bases ship today (`domain.basis("spline", degree=p, continuity=c)`), and the basis/transform abstraction is designed to extend to NURBS and general CAD geometry |
| **Lightweight & fast** | ~14 modules, vectorised NumPy element kernels, sparse COO→CSR assembly, no C extensions required, no hidden global state |
| **Parallel-ready** | Element loops are vectorised and side-effect-free; assembly is a scatter-add, naturally parallelisable across elements (threaded/multiprocessing assembly planned) |
| **Visualization included** | Optional matplotlib plotting of meshes, fields, and boundary groups |
| **Standalone** | No dependency on any other FEM framework |

---

## Feature Overview

### Reference elements

| Element | Singleton | Dim | Reference domain | Basis types | VTK type |
|---|---|---|---|---|---|
| Point | `element.POINT` | 0 | `()` | — | `1` (`VTK_VERTEX`) |
| Line | `element.LINE` | 1 | `[0, 1]` | Lagrange, Bernstein, B-spline | `3` (`VTK_LINE`) |
| Square | `element.SQUARE` | 2 | `[0, 1]²` | Lagrange, Bernstein, B-spline | `9` (`VTK_QUAD`) |
| Cube | `element.CUBE` | 3 | `[0, 1]³` | Lagrange, Bernstein, B-spline | `12` (`VTK_HEXAHEDRON`) |
| Triangle | `element.TRIANGLE` | 2 | `{x, y >= 0, x + y <= 1}` | Lagrange, Bernstein | `5` (`VTK_TRIANGLE`) |
| Tetrahedron | `element.TETRAHEDRON` | 3 | `{x, y, z >= 0, x + y + z <= 1}` | Lagrange, Bernstein | `10` (`VTK_TETRA`) |

### Complete list of basis families (`topo.basis(...)`)

| `basis_type` | Alias | Family | Continuity | Tensor-product / simplex | Supported topologies | Notes |
|---|---|---|---|---|---|---|
| `'std'` | `'lagrange'` | Lagrange (Q / P) | $C^0$ | Both | All bulk | Continuous nodal basis; globally shared DOFs; tensor-product on hypercubes, simplex Vandermonde on triangles/tetrahedra |
| `'discont'` | — | Discontinuous Lagrange (DG) | discontinuous | Both | All bulk | Cell-local DOFs; every element owns its basis functions; designed for DG (`jump`, `mean`, `opposite`) |
| `'bernstein'` | — | Bernstein (Bézier form) | $C^0$ | Both | All bulk | Non-negative, partition of unity; useful for geometry, Bézier extraction, and spline/elevation studies |
| `'spline'` | `'bspline'` | Clamped B-spline (IGA) | $C^c$, $0 \le c < p$ | Tensor-product | `RectilinearTopology` (1D/2D/3D) | Cox–de Boor recursion; knot multiplicity $m = p - c$; default $c = p-1$; active DOF span per element |

**Vector-valued bases** — lift any scalar basis to a vector field with `.vector(dim)`:

```python
ubasis = domain.basis("std", degree=1).vector(2)   # scalar Q1 -> 2D displacement
ns.u_i = "ubasis_ni ?lhs_n"                        # u_i = sum_{n,c} B_n δ_{ic} u_{n,c}
```

DOFs are interleaved as `(scalar_dof * dim + component)`.

**Summary of what ships today:**

- `[x]` **Lagrange** — `'std'` / `'lagrange'` — all bulk topologies (hypercubes + simplices)
- `[x]` **Discontinuous Lagrange (DG)** — `'discont'` — all bulk topologies
- `[x]` **Bernstein / Bézier** — `'bernstein'` — all bulk topologies
- `[x]` **Clamped tensor-product B-splines (IGA)** — `'spline'` / `'bspline'` with configurable continuity $C^c$ — `RectilinearTopology` (1D/2D/3D)
- `[ ]` **NURBS** — *roadmap*: rational weights layered on the B-spline evaluator + `IsoparametricTransform` for curved CAD geometry
- `[x]` **Vector-valued lift** — `.vector(dim)` on any scalar basis
- `[x]` **Discontinuous Galerkin operators** — `jump`, `mean`, `opposite` on interior interfaces

### Extensibility: IGA, splines & NURBS

`nablafem` already supports **isogeometric analysis (IGA)** on structured rectilinear patches via clamped tensor-product B-splines with configurable continuity (`0 <= c < p`):

```python
basis = domain.basis("spline", degree=3, continuity=2)  # C^2 cubic B-splines
```

The design is built for extension:

- **B-spline bases** — implemented in `nablafem.numeric.bspline_1d` (Cox–de Boor recursion) and `nablafem.topology.RectilinearSplineBasis`, with analytic derivatives and exact element-local active DOF spans.
- **NURBS (roadmap)** — the same basis/transform separation allows rational weights to be layered onto the B-spline evaluator and mapped through the existing `IsoparametricTransform` for curved CAD geometry.
- **Lightweight fast kernels** — element evaluation, sparse DOF tracking, and assembly are pure NumPy vectorised operations, so IGA and Lagrange paths share the same fast `LocalArray` / `SparseMatrixCOO` pipeline without a C extension.

### Quadrature (`nablafem.points`)

- **Hypercubes** — tensor-product Gauss-Legendre (`gauss`) and Gauss-Lobatto (`lobatto`).
- **Simplexes** — compact symmetric Dunavant/Keast rules for low degrees, switching to Duffy-collapsed Gauss-Jacobi rules for arbitrarily high polynomial degree.
- **Sampling** — equispaced `uniform` point grids without quadrature weights.
- **Manifolds** — surface Jacobians via `sqrt(det(J^T J))`, outward normals via Nanson's formula.

### Meshes (`nablafem.mesh`)

- `rectilinear`, `unitsquare`, `unitcube` — structured 1D/2D/3D, optional periodic axes.
- `triangles`, `tetrahedra` — structured simplex decompositions (Kuhn 6-tet decomposition for tets).
- `gmsh` — ASCII `.msh` v2.2 and v4.1, preserving physical volume and boundary groups; supports linear Line, Triangle, Quad, Tetrahedron, Hexahedron, and P2 Line elements.

### Solvers (`nablafem.solver`)

- `solve_linear` — one-step linear solve with Dirichlet constraints.
- `newton` — Newton-Raphson with Armijo backtracking line search.
- `optimize` — minimise a scalar energy functional, with `droptol` boundary projection.
- `theta_method` / `impliciteuler` — generalised-theta time stepping (Crank-Nicolson, backward Euler).

### Export & visualization (`nablafem.export`, `nablafem.visualize`)

- `to_vtu` — ASCII VTK UnstructuredGrid (`.vtu`) for ParaView; accepts NumPy arrays or symbolic `TensorExpr`s evaluated at corner vertices; 2D vectors are zero-padded to 3D.
- `save_csv` — equal-length 1D columns.
- `visualize.plot_mesh`, `visualize.plot_field`, `visualize.plot_boundary_groups` — matplotlib-backed 2D mesh and field plots.

### Physical units (`nablafem.unit`)

- `Quantity(value, dim)` — SI base-unit dimension checking with arithmetic operators.
- `SI` — attribute access (`SI.m`, `SI.mm`, `SI.N`, `SI.Pa`, `SI.kPa`, `SI.MPa`, `SI.J`, `SI.W`, `SI.s`, `SI.kg`, `SI.K`, `SI.V`, `SI.A`, `SI.Hz`, ...).
- `parse_unit(spec)`, `create(*specs)`.

---

## Mathematical Foundation

This section states the mathematics that `nablafem` implements, then shows the corresponding code. Every formula below has a direct counterpart in the API.

### 1. The weak form

For a model problem $-\Delta u = f$ in $\Omega \subset \mathbb{R}^d$ with $u = g$ on $\partial\Omega_D$ and $\partial_n u = h$ on $\partial\Omega_N$, multiply by a test function $v$, integrate by parts, and enforce $v = 0$ on $\partial\Omega_D$:

$$\int_\Omega \nabla v \cdot \nabla u \, dV \;-\; \int_{\partial\Omega_N} v \, (\nabla u \cdot n)\, dS \;=\; \int_\Omega v f \, dV .$$

The finite element method seeks $u_h \in V_h$ (and test $v_h \in V_{h,0}$), with $u_h = \sum_n \hat u_n N_n(x)$ where $N_n$ are the shape functions and $\hat u_n$ are the nodal DOFs.

**In nablafem** the unknown is declared symbolically and the basis is built from the topology:

```python
ns.basis = domain.basis("std", degree=2)   # N_n(x): Q2 Lagrange basis
ns.u = "basis_n ?lhs_n"                    # u_h = sum_n N_n * lhs_n
ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"    # f(x)
```

The weak form is written in Einstein notation and compiled by `Namespace`:

```python
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
```

This is exactly $\int_\Omega \nabla N_n \cdot \nabla u_h \, dV - \int_\Omega N_n f \, dV$ in index form: `∇_i(basis_n)` is $\partial_i N_n$, `∇_i(u)` is $\partial_i u_h$, and the repeated index $i$ is summed.

### 2. Reference elements, isoparametric maps, and Jacobians

Every element uses a canonical reference domain $\hat K$ (e.g. $\hat K = [0,1]^d$ for squares/cubes, the unit simplex $\{x \ge 0,\; \sum x_i \le 1\}$ for triangles/tetrahedra). The map $\Phi_K : \hat K \to K$ is **isoparametric**:

$$x(\xi) = \sum_a N_a(\xi)\, x_a, \qquad J(\xi) = \frac{\partial x}{\partial \xi} \in \mathbb{R}^{d \times d}, \qquad dV = |\det J(\xi)|\, d\hat K .$$

For codimension‑1 facets (boundaries and interfaces), the **surface Jacobian** is the metric determinant

$$dS = \sqrt{\det\!\big(J^\top J\big)}\, d\hat S,$$

and the outward unit normal follows **Nanson's formula**

$$n \;=\; \frac{J^{-\top} n_{\mathrm{ref}}}{\|J^{-\top} n_{\mathrm{ref}}\|}.$$

**In nablafem:** `AffineTransform` (rectilinear) and `IsoparametricTransform` (unstructured) implement $\Phi_K$; `transform.metric_det(J)` computes $\sqrt{\det(J^\top J)}$ (reducing to $|\det J|$ when $d = \dim \hat K$); `transform.physical_normal(J, n_ref)` implements Nanson's formula; `transform.grad_to_physical(dN_dxi, J)` maps reference gradients to physical gradients via

$$\nabla_x N = J^{-\top} \nabla_\xi N .$$

### 3. Quadrature

Integrals over $\hat K$ are replaced by quadrature sums:

$$\int_{\hat K} g(\xi)\, d\hat\xi \;\approx\; \sum_{q=1}^{n_q} w_q\, g(\xi_q).$$

- **Hypercubes:** tensor-product Gauss–Legendre (exact for polynomial degree $\le 2 n_q - 1$) and Gauss–Lobatto rules.
- **Simplexes:** compact symmetric Dunavant/Keast rules for low degree, Duffy-collapsed Gauss–Jacobi for arbitrary degree.
- **Duffy collapse** for a triangle: $\int_0^1 \int_0^{1-x} g(x,y)\,dy\,dx = \int_0^1 (1-u)\int_0^1 g(u, (1-u)v)\,dv\,du$, implemented via Gauss–Jacobi with weight $(1-u)^1$.

**In nablafem:** `points.gauss_hypercube`, `points.gauss_triangle`, `points.gauss_tetrahedron` return `Points(coords, weights)`. Passing `degree=6` to `domain.integral(..., degree=6)` selects the quadrature order; `sample.Sample` evaluates the expression at $\xi_q$ and accumulates $\sum_q w_q |\det J(\xi_q)|\, g(\xi_q)$.

### 4. Reference bases

- **Lagrange:** 1D via nodal polynomials $\ell_i(x) = \prod_{j\ne i} \frac{x - x_j}{x_i - x_j}$, tensor-product in higher dimensions, or the simplex Vandermonde construction.
- **Bernstein:** $B_{i,p}(x) = \binom{p}{i} x^i (1-x)^{p-i}$ — non-negative, partition of unity.
- **B-splines:** Cox–de Boor recursion. For knot vector $\{k_j\}$ and degree $p$,

$$B_{i,0}(x) = \mathbf{1}_{[k_i, k_{i+1})}(x), \qquad B_{i,p}(x) = \frac{x - k_i}{k_{i+p} - k_i} B_{i,p-1}(x) + \frac{k_{i+p+1} - x}{k_{i+p+1} - k_{i+1}} B_{i+1,p-1}(x),$$

with derivative

$$B'_{i,p}(x) = \frac{p}{k_{i+p}-k_i} B_{i,p-1}(x) - \frac{p}{k_{i+p+1}-k_{i+1}} B_{i+1,p-1}(x).$$

Continuity at a knot of multiplicity $m$ is $C^{p-m}$. `nablafem` uses multiplicity $m = p - c$ to obtain continuity $C^c$ with $0 \le c < p$ (default $c = p-1$).

**In nablafem:** `numeric.lagrange_1d`, `numeric.bernstein_1d`, `numeric.bspline_1d`; `element.Reference.eval_basis(basis_type, degree, xi, deriv)`; and `topology.RectilinearSplineBasis` for tensor-product splines with active-DOF span tracking.

### 5. Symbolic tensor graph and automatic differentiation

Each expression is a node in a **DAG** of `TensorExpr` with static shape. Differentiation follows the chain rule symbolically, so a residual $R(u)$ written as an expression yields its exact tangent

$$J_{mn} = \frac{\partial R_m}{\partial \hat u_n},$$

and a scalar energy functional $\Pi(u)$ yields both its first variation (residual) and second variation (Hessian):

$$\delta \Pi(u; v) = \left.\frac{d}{d\varepsilon}\Pi(u + \varepsilon v)\right|_{\varepsilon=0}, \qquad \delta^2 \Pi(u; v, w) = \left.\frac{d^2}{d\varepsilon\, d\delta}\Pi(u + \varepsilon v + \delta w)\right|_{0,0}.$$

**In nablafem:** `function.derivative(expr, arg)` or `expr.derivative(arg)` walks the graph and returns a new `TensorExpr`. Calling it twice gives the Hessian, e.g. `energy.derivative("lhs").derivative("lhs")`. The `Integral.derivative(arg)` method wraps this at the integration level.

Example (nonlinear p-Laplacian energy, $p=3$):

$$E(u) = \int_\Omega \Big[\tfrac{1}{p}\big(|\nabla u|^2 + \varepsilon\big)^{p/2} - f u\Big]\, dV .$$

```python
energy = domain.integral(f"(1 / {p}) (u_,i u_,i + {eps})^({p / 2}) dV - f u dV" @ ns, degree=4)
res = energy.derivative("lhs")   # symbolic dE/du  -> residual
lhs = solver.newton("lhs", res, constrain=cons)
```

### 6. Element-local sparse DOF tracking

For element $K$, let $\mathcal{A}(K)$ be the set of global DOF indices active on $K$. Any element-local tensor has a sparse DOF axis indexed by $\mathcal{A}(K)$ instead of the full global set $\{1,\dots,N\}$. If $B_K \in \mathbb{R}^{n_{\text{loc}} \times n_{\text{loc}}}$ is the element matrix and $\mathcal{A}(K)$ its DOF list, assembly is the scatter-add

$$A_{\mathcal{A}(K)_i,\, \mathcal{A}(K)_j} \;\mathrel{+}=\; (B_K)_{ij}.$$

Because every node of the expression graph propagates $\mathcal{A}(K)$ through `LocalArray(values, dof_indices)`, the Jacobian $J_{mn} = \partial R_m/\partial \hat u_n$ never forms a dense global matrix.

**In nablafem:** `function.LocalArray`; `sample._accumulate_local_into_result`; `sparse.SparseMatrixCOO.add_block`; final conversion via `.to_scipy_csr()`.

### 7. Einstein notation and the `Namespace` compiler

The string `'∇_i(basis_n) ∇_i(u) dV'` is parsed into:

- `basis_n`: basis expression with a free index $n$ → shape `(n_dofs,)`.
- `∇_i(basis_n)`: gradient w.r.t. $x_i$, appending index $i$ → shape `(n_dofs, d)`.
- `u`: alias for `basis_n ?lhs_n`, the field $u_h(x) = \sum_n N_n(x)\,\hat u_n$.
- Repeated index $i$: Einstein sum $\sum_i \partial_i N_n\, \partial_i u_h$.
- `dV`: multiplication by the Jacobian determinant (registered by `ns.define_for("x", jacobians=("dV","dS"))`).

Comma notation `'basis_n,i u_,i dV'` is equivalent to `∇_i(basis_n) ∇_i(u) dV`. General contractions use the same index rules: `'eps_kk delta_ij + 2 mu eps_ij'` is $\varepsilon_{kk}\delta_{ij} + 2\mu\,\varepsilon_{ij}$.

**In nablafem:** `expression.Namespace` compiles the string; `'...' @ ns` invokes `Namespace.__rmatmul__`; results are `TensorExpr` nodes.

### 8. Dirichlet constraint projection & solvers

Dirichlet data $u = g$ on $\Gamma_D$ is not imposed by hard elimination. Instead, the trace of $g$ is **variationally projected** onto the discrete boundary space by minimising the $L^2(\Gamma_D)$ error:

$$\hat c \;=\; \arg\min_{\hat v \in \mathbb{R}^N} \int_{\Gamma_D} \big(v_h - g\big)^2\, dS .$$

Differentiating gives the normal equations

$$M\,\hat c = b, \qquad M_{mn} = \int_{\Gamma_D} N_m N_n\, dS, \qquad b_m = \int_{\Gamma_D} N_m g\, dS .$$

A DOF $m$ is **inactive** (constrained) if $M_{mm} > \text{droptol}$; otherwise it does not touch $\Gamma_D$ and is left free (`NaN`). For active DOFs the projected value $g_m$ is used directly.

**In nablafem:** this is exactly

```python
sqr = domain.boundary["left"].integral("(u - g)^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)
```

which computes the Hessian $M$ of the functional $\int_{\Gamma_D}(u-g)^2\,dS$ (via double symbolic AD) and marks DOFs with $M_{mm} \le \text{droptol}$ as free (`NaN`), all others as fixed to the projected values.

Once $\hat c$ is known, the constrained linear system is reduced to the free block:

$$A_{ff}\,\hat u_f \;=\; b_f - A_{fc}\,\hat c,$$

implemented by `Matrix.solve_constrained(rhs, constrain=cons, ...)`. Passing `constrain=cons` to `solve_linear`, `newton`, `optimize`, `theta_method`, or `impliciteuler` performs this reduction automatically.

For nonlinear problems the residual $R(\hat u) = 0$ is solved by Newton–Raphson:

$$\hat u^{(k+1)} = \hat u^{(k)} - \alpha_k \big(J(\hat u^{(k)})\big)^{-1} R(\hat u^{(k)}), \qquad J = \frac{\partial R}{\partial \hat u},$$

with optional Armijo backtracking choosing $\alpha_k$ to decrease $\|R(\hat u^{(k)})\|$. **In nablafem:** `solver.newton(..., linesearch=True)`.

For time-dependent problems $\partial_t M(u) + R(u) = 0$, the generalised-$\theta$ scheme gives

$$M(u^{n+1}) - M(u^n) + \Delta t\Big[\theta R(u^{n+1}) + (1-\theta) R(u^n)\Big] = 0,$$

with $\theta = 1$ (backward Euler) and $\theta = 0.5$ (Crank–Nicolson). **In nablafem:** `solver.theta_method(..., theta=0.5)` and `solver.impliciteuler(...)`.

### 9. Discontinuous Galerkin operators

On interior interfaces $\Gamma_{\mathrm{int}}$ with sides $+$ and $-$:

$$[\![u]\!] = u^+ - u^-, \qquad \{\!\{u\}\!\!\} = \tfrac12 (u^+ + u^-).$$

**In nablafem:** `function.jump(u)`, `function.mean(u)`, `function.opposite(u)` (the minus-side evaluation). The plus/minus facet transforms are aligned by `topology._match_facet_transform` so both sides evaluate at the same physical points.

### 10. Physical units

`nablafem.unit` implements dimension checking with the 7 SI base dimensions $(\mathrm{m}, \mathrm{s}, \mathrm{kg}, \mathrm{K}, \mathrm{A}, \mathrm{mol}, \mathrm{cd})$. Multiplication adds exponents, division subtracts them, and addition requires equal dimensions. **In nablafem:**

```python
from nablafem.unit import SI
E = 210.0 * SI.GPa
print(E.in_units(SI.Pa))    # 2.1e11
```

---

## Quick Start

### Solve your first PDE

```python
import numpy as np
from nablafem import Namespace, export, function as fn, mesh, solver

# 1. Mesh and geometry
domain, geom = mesh.unitsquare(12, 12)

# 2. Symbolic namespace
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))

# 3. Finite element basis and unknown
ns.basis = domain.basis("std", degree=2)
ns.u = "basis_n ?lhs_n"
ns.uexact = "sin(pi x_0) sin(pi x_1)"
ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

# 4. Homogeneous Dirichlet BC via boundary L^2 projection
sqr = domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4)
cons = solver.optimize("lhs", sqr, droptol=1e-15)

# 5. Weak form and solve
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=6)
lhs = solver.solve_linear("lhs", res, constrain=cons)

# 6. Error against the exact solution
l2 = np.sqrt(domain.integrate("(u - uexact)^2 dV" @ ns, degree=6, lhs=lhs))
h1 = np.sqrt(domain.integrate("(u_,i - uexact_,i) (u_,i - uexact_,i) dV" @ ns, degree=6, lhs=lhs))
print(f"L2 error: {l2:.3e}, H1 error: {h1:.3e}")

# 7. Export for ParaView
export.to_vtu("poisson_2d.vtu", domain,
              point_data={"u": ns.u, "grad_u": fn.grad(ns.u, geom)},
              arguments={"lhs": lhs})
```

### Step-by-step explanation

| Step | Mathematics | Code |
|---|---|---|
| 1 | Mesh $\mathcal{T}_h$ of $\Omega=[0,1]^2$; map $\Phi_K$ | `mesh.unitsquare(12, 12)` |
| 2 | Coordinate symbol $x$; measures $dV = |\det J|\,d\hat K$, $dS = \sqrt{\det(J^\top J)}\,d\hat S$ | `ns.define_for("x", jacobians=("dV", "dS"))` |
| 3 | $u_h(x) = \sum_n N_n(x)\,\hat u_n$; data $f(x)$ | `ns.u = "basis_n ?lhs_n"`, `ns.f = "..."` |
| 4 | $\hat c = \arg\min \int_{\Gamma_D}(v_h-g)^2\,dS$; free if $M_{mm} \le \text{droptol}$ | `solver.optimize("lhs", sqr, droptol=1e-15)` |
| 5 | Residual $R_m = \int_\Omega \nabla N_m\cdot\nabla u_h\,dV - \int_\Omega N_m f\,dV$; solve $J\hat u = -R$ with $A_{ff}\hat u_f = b_f - A_{fc}\hat c$ | `domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns)`, `solver.solve_linear(...)` |
| 6 | $\|u_h - u\|_{L^2}$, $\|\nabla(u_h-u)\|_{L^2}$ | `domain.integrate("(u - uexact)^2 dV" @ ns, lhs=lhs)` |
| 7 | Write field + derived expressions to VTK | `export.to_vtu(...)` |

---

## Examples

| Example | File | Demonstrates |
|---|---|---|
| 2D Poisson | `examples/poisson_2d.py` | P2 Lagrange triangles, ∇ notation, L²/H¹ error, VTU export |
| Nonlinear p-Laplacian | `examples/nonlinear_plaplacian.py` | Energy functional, symbolic AD, Newton-Raphson |
| Linear elasticity | `examples/linear_elasticity_2d.py` | Vector basis, strain/stress, traction BC |
| B-spline IGA | `examples/bspline_iga_poisson.py` | C¹ quadratic B-splines on a rectilinear mesh |
| Transient heat | `examples/transient_heat.py` | Crank-Nicolson θ-method, inertia + residual split |
| 1D DG advection–diffusion | `examples/dg_advection_1d.py` | Discontinuous P1 basis, SIP-DG + upwind, Nitsche lifting |

Run any example:

```bash
PYTHONPATH=src python3 examples/poisson_2d.py
```

---

## Results & Figures

### 1. 2D Poisson (triangular mesh)
![2D Poisson solution and mesh](https://raw.githubusercontent.com/magshaban/nablafem/main/figs/poisson_2d.png)

### 2. 2D plane-strain linear elasticity (uniaxial tension patch test)
![2D linear elasticity displacement magnitude](https://raw.githubusercontent.com/magshaban/nablafem/main/figs/linear_elasticity_2d.png)

### 3. Nonlinear p-Laplacian
![p-Laplacian solution field](https://raw.githubusercontent.com/magshaban/nablafem/main/figs/nonlinear_plaplacian.png)

### 4. B-spline IGA Poisson
![B-spline IGA Poisson solution](https://raw.githubusercontent.com/magshaban/nablafem/main/figs/bspline_iga_poisson.png)

### 5. Transient 1D heat equation (Crank–Nicolson)
![Transient heat solution profiles](https://raw.githubusercontent.com/magshaban/nablafem/main/figs/transient_heat.png)

### 6. 1D DG advection–diffusion
![1D DG advection-diffusion solution with boundary-layer zoom](https://raw.githubusercontent.com/magshaban/nablafem/main/figs/dg_advection_1d.png)

---

## Installation

### Requirements

- Python **3.9+**
- `numpy >= 1.24`
- `scipy >= 1.10`
- `matplotlib >= 3.7` (optional, for `nablafem.visualize`)
- `pytest >= 7.0` (optional, for the test suite)

### Install from PyPI

```bash
pip install nablafem
```

### Install from source

```bash
git clone https://github.com/magshaban/nablafem.git
cd nablafem
pip install -e .
```

Or, without installing:

```bash
PYTHONPATH=src python3 examples/poisson_2d.py
```

### Editable install with dev dependencies

```bash
pip install -e ".[dev]"
```

### Optional plotting extra

```bash
pip install -e ".[plot]"
```

---

## Advanced Usage

### Energy functional minimisation (double AD Hessian)

Instead of writing the weak form by hand, write the scalar energy functional

$$\Pi(u) = \int_\Omega \left(\tfrac{1}{2}|\nabla u|^2 - f u\right) dV$$

and let `solver.optimize` differentiate it twice:

```python
energy = domain.integral("(0.5 u_,i u_,i - f u) dV" @ ns, degree=6)
lhs = solver.optimize("lhs", energy, constrain=cons)
```

### Nonlinear p-Laplacian (Newton-Raphson + AD)

Minimise

$$E(u) = \int_\Omega \left[\tfrac{1}{p}(|\nabla u|^2 + \varepsilon)^{p/2} - f u\right] dV, \qquad p = 3:$$

```python
p, eps = 3.0, 1e-4
energy = domain.integral(f"(1 / {p}) (u_,i u_,i + {eps})^({p / 2}) dV - f u dV" @ ns, degree=4)
res = energy.derivative("lhs")
lhs = solver.newton("lhs", res, constrain=cons, tol=1e-10, verbose=True)
```

### 2D plane-strain linear elasticity

With Lamé parameters $\lambda, \mu$, strain $\varepsilon_{ij} = \tfrac12(u_{i,j} + u_{j,i})$, and stress $\sigma_{ij} = \lambda \varepsilon_{kk}\delta_{ij} + 2\mu \varepsilon_{ij}$, equilibrium in weak form is $\int_\Omega \sigma_{ij}\, \partial_j v_i\, dV = \int_{\Gamma_N} t_i v_i\, dS$:

```python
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

res = (domain.integral("ubasis_ni,j stress_ij dV" @ ns, degree=2)
       - domain.boundary["right"].integral("ubasis_ni traction_i dS" @ ns, degree=2))
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

### Isogeometric analysis with C¹ B-splines

Use B-splines with continuity $C^c$:

```python
domain, geom = mesh.unitsquare(5, 5)
ns.basis = domain.basis("spline", degree=2)  # C^1 continuity by default
ns.u = "basis_n ?lhs_n"
ns.f = "2 (x_0 (1 - x_0) + x_1 (1 - x_1))"

cons = solver.optimize("lhs",
    domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4),
    droptol=1e-15)
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
lhs = solver.solve_linear("lhs", res, constrain=cons)
```

### Transient heat equation (Crank-Nicolson)

For $\partial_t u - \Delta u = 0$:

$$M(u^{n+1} - u^n) + \Delta t\Big[\theta K u^{n+1} + (1-\theta) K u^n\Big] = 0,$$

with $M_{mn} = \int_\Omega N_m N_n\,dV$ (inertia) and $K_{mn} = \int_\Omega \nabla N_m \cdot \nabla N_n\,dV$ (residual):

```python
domain, geom = mesh.rectilinear([np.linspace(0, 1, 17)])
ns.basis = domain.basis("std", degree=1)
ns.u = "basis_n ?lhs_n"
ns.u0 = "sin(pi x_0)"

lhs0 = solver.optimize("lhs", domain.integral("(u - u0)^2 dV" @ ns, degree=4))
cons = solver.optimize("lhs",
    domain.boundary["left,right"].integral("u^2 dS" @ ns, degree=2),
    droptol=1e-15)

inertia = domain.integral("basis_n u dV" @ ns, degree=2)
residual = domain.integral("basis_n,i u_,i dV" @ ns, degree=2)

for step, sol in enumerate(
    solver.theta_method("lhs", residual, inertia, timestep=0.005,
                        lhs0=lhs0, theta=0.5, nsteps=10, constrain=cons),
    start=1,
):
    print(f"step {step:2d}: max(u) = {np.max(sol):.6f}")
```

### Gmsh import & ParaView export

```python
domain, geom = mesh.gmsh("mesh.msh")  # ASCII .msh v2.2 and v4.1
ns.basis = domain.basis("std", degree=1)
ns.u = "basis_n ?lhs_n"

cons = solver.optimize("lhs", domain.boundary["left"].integral("u^2 dS" @ ns, degree=2), droptol=1e-15)
res = domain.integral("basis_n,i u_,i dV - basis_n dV" @ ns, degree=2)
lhs = solver.solve_linear("lhs", res, constrain=cons)

export.to_vtu("solution.vtu", domain,
              point_data={"u": ns.u, "grad_u": fn.grad(ns.u, geom)},
              arguments={"lhs": lhs})
export.save_csv("dofs.csv", {"dof": range(len(lhs)), "u": lhs})
```

### Visualize a solution

```python
import matplotlib.pyplot as plt
from nablafem import Namespace, mesh, solver, visualize

domain, geom = mesh.unitsquare(16, 16)
ns = Namespace()
ns.x = geom
ns.define_for("x", jacobians=("dV", "dS"))
ns.basis = domain.basis("std", degree=1)
ns.u = "basis_n ?lhs_n"
ns.f = "2 pi^2 sin(pi x_0) sin(pi x_1)"

cons = solver.optimize("lhs",
    domain.boundary["left,right,bottom,top"].integral("u^2 dS" @ ns, degree=4),
    droptol=1e-15)
res = domain.integral("∇_i(basis_n) ∇_i(u) dV - f basis_n dV" @ ns, degree=4)
lhs = solver.solve_linear("lhs", res, constrain=cons)

fig, ax = plt.subplots()
visualize.plot_mesh(domain, ax=ax, alpha=0.3)
visualize.plot_field(domain, ns.u, arguments={"lhs": lhs}, ax=ax, cmap="viridis")
ax.set_title("Poisson solution u(x, y)")
plt.show()
```

### Physical units

```python
from nablafem.unit import SI, Quantity, parse_unit

L = 2.0 * SI.m
E = 210.0 * SI.GPa
stress = 10.0 * SI.MPa
print(stress.in_units(SI.Pa))   # 1e7
print((E * 1.0).is_dimensionless)  # False
```

### Scripting without installation

All examples run directly from the repository root:

```bash
PYTHONPATH=src python3 examples/poisson_2d.py
PYTHONPATH=src python3 examples/nonlinear_plaplacian.py
PYTHONPATH=src python3 examples/linear_elasticity_2d.py
PYTHONPATH=src python3 examples/bspline_iga_poisson.py
PYTHONPATH=src python3 examples/transient_heat.py
PYTHONPATH=src python3 examples/dg_advection_1d.py
```

---

## Architecture

`nablafem` separates **mesh topology**, **geometry mapping**, **symbolic weak forms**, **quadrature sampling**, **solvers**, **export**, and **visualization**:

```text
                  ┌─────────────────────────────────────────────┐
                  │                 mesh                        │
                  │  rectilinear · triangles · tetrahedra · gmsh│
                  └──────────────────────┬──────────────────────┘
                                         │
                                         ▼
   ┌───────────────────┐      ┌───────────────────────┐
   │  element / points │◄─────┤      topology         │
   │  references, quad │      │  bulk · boundary ·    │
   └───────────────────┘      │  interfaces           │
                              └───────────┬───────────┘
                                          │
              ┌───────────────────────────┼───────────────────────────┐
              ▼                           ▼                           ▼
      ┌───────────────┐           ┌───────────────┐           ┌───────────────┐
      │  function     │◄─────────►│  expression   │           │   transform   │
      │  TensorExpr   │           │  Namespace    │           │   affine /    │
      │  sparse AD    │           │  weak forms   │           │   isoparam.   │
      └───────┬───────┘           └───────────────┘           └───────────────┘
              │
              ▼
      ┌───────────────┐      ┌───────────────┐
      │   sample      │─────►│    solver     │
      │  Sample       │      │  linear ·     │
      │  Integral     │      │  Newton · θ   │
      └───────────────┘      └───────┬───────┘
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
             ┌───────────────┐               ┌───────────────┐
             │    export     │               │    matrix     │
             │  VTU · CSV    │               │  scipy · numpy│
             └───────┬───────┘               └───────────────┘
                     │
                     ▼
             ┌───────────────┐
             │  visualize    │
             │  matplotlib   │
             │  contour ·    │
             │  field · mesh │
             └───────────────┘
```

---

## Performance & Parallel Computing

### What is available today

- **Vectorised element kernels** — every `TensorExpr` node evaluates on the element's full quadrature point set in a single NumPy operation.
- **Element-local sparse AD** — Jacobians and Hessians are assembled as `(n_local, n_local)` blocks straight into COO storage; global dense intermediates are never formed.
- **Sparse COO → CSR assembly** — `SparseMatrixCOO` accumulates blocks and converts once to SciPy CSR.
- **Pluggable backends** — SciPy CSR (`spsolve`, Jacobi-preconditioned `cg`, `gmres`) or NumPy dense, selectable globally or per solve.
- **No heavy runtime** — only `numpy` and `scipy` are required; no C extensions, no hidden global state.

### Parallelisation strategy

The library is **parallel-ready by design**, even though explicit multi-threading/multi-processing is not yet wired in:

- **Element loops are independent and side-effect-free** — each element evaluation only reads its own geometry, basis, quadrature points, and local DOF slice. That means element assembly is a natural **scatter-add**, which can be split across threads or processes with no algorithmic change.
- **`Sample` and `Integral` are pure functions of topology + expression** — they can be evaluated element-by-element or chunk-by-chunk and reduced into a global `SparseMatrixCOO` / RHS vector. A `ThreadPoolExecutor` or `ProcessPoolExecutor` over element indices (or element chunks) is straightforward to add.
- **Sparse assembly is already block-structured** — `SparseMatrixCOO.add_block(row_idx, col_idx, block)` receives `(n_local, n_local)` blocks; merging per-worker COO accumulators is a simple concatenation.
- **Linear solves** — SciPy CSR backends (`spsolve`, `cg`, `gmres`) delegate to SciPy's compiled solvers; `cg`/`gmres` are iterative and can be swapped for parallel preconditioners as needed.
- **NumPy kernels** — BLAS/LAPACK under NumPy already uses multiple threads for dense operations (via OpenBLAS/MKL), depending on the environment.

### Planned / extension points

- **Threaded or `multiprocessing` element assembly** — parallel `Sample.integrate` / `Integral.eval` over element chunks.
- **Per-worker COO accumulators** merged into one CSR matrix.
- **Distributed / MPI backends** — for large meshes and parallel linear solves.
- **NURBS + curved CAD geometry** — rational weights on the B-spline evaluator + `IsoparametricTransform`.

If you need parallelism today, you can safely wrap the example scripts in a `concurrent.futures` pool **at the element level** — the element-local evaluation and DOF-slice design (`LocalArray(values, dof_indices)`) guarantees no shared mutable state inside element evaluation.

---

## Module Layout

```text
nablafem/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── EXAMPLES.md
├── nablafem_paper.pdf
├── docs/
│   ├── index.md
│   ├── concepts.md
│   ├── tutorials.md
│   └── api.md
├── figs/
│   ├── NablaFEM_Logo.png
│   ├── poisson_2d.png
│   ├── linear_elasticity_2d.png
│   ├── nonlinear_plaplacian.png
│   ├── bspline_iga_poisson.png
│   ├── transient_heat.png
│   └── dg_advection_1d.png
├── examples/
│   ├── poisson_2d.py
│   ├── nonlinear_plaplacian.py
│   ├── linear_elasticity_2d.py
│   ├── bspline_iga_poisson.py
│   ├── transient_heat.py
│   └── dg_advection_1d.py
├── src/nablafem/
│   ├── numeric.py       # Quadrature math, Lagrange/Bernstein/B-spline 1D evaluators
│   ├── unit.py          # Lightweight dimension-checked SI physical units
│   ├── points.py        # Hypercube & simplex quadrature and evaluation point sets
│   ├── element.py       # Reference elements (Point, Line, Square, Cube, Tri, Tet)
│   ├── transform.py     # Affine, isoparametric & composed transforms, Nanson normals
│   ├── topology.py      # Rectilinear, Unstructured, Boundary/Interface, B-spline basis
│   ├── mesh.py          # Structured generators & Gmsh .msh v2.2/v4.1 ASCII parser
│   ├── function.py      # Symbolic tensor graph, exact sparse-DOF AD, calculus & DG ops
│   ├── expression.py    # Einstein-notation weak-form parser & Namespace
│   ├── sample.py        # Quadrature Sample & differentiable multi-domain Integral
│   ├── sparse.py        # COO/CSR sparse accumulator utilities
│   ├── matrix/          # Abstract Matrix + SciPy CSR & NumPy dense backends
│   ├── solver.py        # solve_linear, newton, optimize, theta_method, impliciteuler
│   ├── export.py        # ParaView ASCII VTU XML & CSV exporters
│   └── visualize.py     # matplotlib mesh & field plotting (optional dependency)
└── tests/
    ├── test_elements_points.py
    ├── test_function_ad.py
    ├── test_mesh_topology.py
    └── test_solver_pde.py
```

---

## Running Tests

```bash
pytest -v
```

The suite covers:

- `tests/test_elements_points.py` — reference elements and quadrature rules.
- `tests/test_function_ad.py` — symbolic graph and automatic differentiation.
- `tests/test_mesh_topology.py` — mesh generators, boundaries, interfaces.
- `tests/test_solver_pde.py` — end-to-end linear and nonlinear PDE solves.

You can also run tests without installing:

```bash
PYTHONPATH=src pytest -v
```

---

## Documentation

- [`nablafem_paper.pdf`](https://github.com/magshaban/nablafem/blob/main/nablafem_paper.pdf) — **full technical report** with mathematical formulations, architecture, and benchmark results.
- [`docs/index.md`](https://github.com/magshaban/nablafem/blob/main/docs/index.md) — overview and package layout.
- [`docs/concepts.md`](https://github.com/magshaban/nablafem/blob/main/docs/concepts.md) — architecture, sparse local AD, Einstein notation.
- [`docs/tutorials.md`](https://github.com/magshaban/nablafem/blob/main/docs/tutorials.md) — worked examples from Poisson to elasticity.
- [`docs/api.md`](https://github.com/magshaban/nablafem/blob/main/docs/api.md) — module-by-module API reference.
- [`EXAMPLES.md`](https://github.com/magshaban/nablafem/blob/main/EXAMPLES.md) — full gallery with mathematical formulations and generated figures.

---

## Citation & Archiving

If you use `nablafem` in academic work, please cite the software and the accompanying technical report.

```bibtex
@software{nablafem,
  title  = {nablafem: A Lightweight Symbolic Finite Element Library in Python for Scientific Computing},
  author = {Shaban, Maged},
  year   = {2026},
  url    = {https://github.com/magshaban/nablafem},
  orcid  = {0000-0001-7362-9916},
  doi    = {10.5281/zenodo.25548687}
}

@techreport{nablafem_report,
  title       = {nablafem: A Lightweight Symbolic Finite Element Library in Python for Scientific Computing},
  author      = {Shaban, Maged},
  institution = {Technological University Dublin},
  year        = {2026},
  note        = {Technical report available at \url{https://github.com/magshaban/nablafem/blob/main/nablafem_paper.pdf}}
}
```

A [`CITATION.cff`](https://github.com/magshaban/nablafem/blob/main/CITATION.cff) file is also provided in the repository root and archived on Zenodo under Concept DOI `10.5281/zenodo.25548687`.

---

## License

MIT — see [`LICENSE`](https://github.com/magshaban/nablafem/blob/main/LICENSE).