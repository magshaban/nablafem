"""Tests for reference elements, quadrature rules, and basis functions."""

import numpy as np
import pytest

from nablafem import element, numeric, points


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 7])
def test_gauss_hypercube_1d_exactness(degree):
    pts = points.gauss_hypercube(1, degree)
    x = pts.coords[:, 0]
    exact = 1.0 / (degree + 1)
    approx = float(np.sum(pts.weights * (x ** degree)))
    assert np.isclose(approx, exact, atol=1e-13)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_gauss_triangle_exactness(degree):
    pts = points.gauss_triangle(degree)
    x, y = pts.coords[:, 0], pts.coords[:, 1]
    assert np.isclose(np.sum(pts.weights), 0.5, atol=1e-13)
    # Integral of x^a * y^b over unit triangle = a! * b! / (a + b + 2)!
    import math

    for a in range(degree + 1):
        b = degree - a
        exact = math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)
        approx = float(np.sum(pts.weights * (x ** a) * (y ** b)))
        assert np.isclose(approx, exact, atol=1e-12), f"deg={degree}, ({a},{b}): {approx} vs {exact}"


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_gauss_tetrahedron_exactness(degree):
    pts = points.gauss_tetrahedron(degree)
    x, y, z = pts.coords[:, 0], pts.coords[:, 1], pts.coords[:, 2]
    assert np.isclose(np.sum(pts.weights), 1.0 / 6.0, atol=1e-13)
    import math

    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            c = degree - a - b
            exact = (
                math.factorial(a) * math.factorial(b) * math.factorial(c)
                / math.factorial(a + b + c + 3)
            )
            approx = float(np.sum(pts.weights * (x ** a) * (y ** b) * (z ** c)))
            assert np.isclose(approx, exact, atol=1e-12)


@pytest.mark.parametrize(
    "ref,deg",
    [
        (element.LINE, 1), (element.LINE, 2), (element.LINE, 3),
        (element.SQUARE, 1), (element.SQUARE, 2), (element.SQUARE, 3),
        (element.CUBE, 1), (element.CUBE, 2),
        (element.TRIANGLE, 1), (element.TRIANGLE, 2), (element.TRIANGLE, 3),
        (element.TETRAHEDRON, 1), (element.TETRAHEDRON, 2),
    ],
)
def test_lagrange_partition_of_unity_and_kronecker(ref, deg):
    nodes = ref.local_nodes(deg)
    vals = ref.eval_basis("std", deg, nodes, deriv=0)
    # Kronecker delta property at Lagrange nodes
    assert np.allclose(vals, np.eye(len(nodes)), atol=1e-12)
    # Partition of unity at random/quadrature points
    q = ref.getpoints("gauss", deg + 1)
    qvals = ref.eval_basis("std", deg, q.coords, deriv=0)
    assert np.allclose(np.sum(qvals, axis=1), 1.0, atol=1e-12)
    # Gradient sums to zero
    gvals = ref.eval_basis("std", deg, q.coords, deriv=1)
    assert np.allclose(np.sum(gvals, axis=1), 0.0, atol=1e-11)


@pytest.mark.parametrize("ref,deg", [(element.LINE, 3), (element.SQUARE, 2), (element.TRIANGLE, 2), (element.TETRAHEDRON, 2)])
def test_bernstein_partition_of_unity_and_nonneg(ref, deg):
    q = ref.getpoints("gauss", deg + 1)
    vals = ref.eval_basis("bernstein", deg, q.coords, deriv=0)
    assert np.all(vals >= -1e-14)
    assert np.allclose(np.sum(vals, axis=1), 1.0, atol=1e-12)
    # Verify finite-difference gradient matches analytic gradient
    g_ana = ref.eval_basis("bernstein", deg, q.coords, deriv=1)
    eps = 1e-7
    for d in range(ref.ndims):
        dx = np.zeros_like(q.coords)
        dx[:, d] = eps
        vp = ref.eval_basis("bernstein", deg, q.coords + dx, deriv=0)
        vm = ref.eval_basis("bernstein", deg, q.coords - dx, deriv=0)
        g_fd = (vp - vm) / (2 * eps)
        assert np.allclose(g_ana[:, :, d], g_fd, atol=1e-6)


def test_bspline_1d_partition_of_unity():
    knots = [0, 0, 0, 0, 1, 2, 3, 4, 4, 4, 4]
    x = np.linspace(0.0, 4.0, 50)
    vals = numeric.bspline_1d(knots, 3, x, deriv=0)
    assert np.all(vals >= -1e-14)
    assert np.allclose(np.sum(vals, axis=1), 1.0, atol=1e-12)
    dvals = numeric.bspline_1d(knots, 3, x, deriv=1)
    assert np.allclose(np.sum(dvals, axis=1), 0.0, atol=1e-12)
