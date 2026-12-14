"""Edge cases: infeasible, unbounded, degenerate/cycling, bounds, integer gaps."""

import numpy as np
import pytest

from simplex_ip import branch_and_bound, revised_simplex, solve_lp


def test_infeasible_lp():
    # x >= 3 and x <= 1  ->  -x <= -3, x <= 1
    res = solve_lp([1.0], [[-1.0], [1.0]], [-3.0, 1.0])
    assert res["status"] == "infeasible"


def test_unbounded_lp():
    res = solve_lp([1.0, 1.0], [[1.0, -1.0]], [1.0])
    assert res["status"] == "unbounded"


def test_beale_cycling_example():
    """Classic LP on which naive Dantzig pivoting cycles; Bland fallback must finish."""
    c = [0.75, -150.0, 0.02, -6.0]
    A = [[0.25, -60.0, -0.04, 9.0],
         [0.5, -90.0, -0.02, 3.0],
         [0.0, 0.0, 1.0, 0.0]]
    b = [0.0, 0.0, 1.0]
    res = solve_lp(c, A, b)
    assert res["status"] == "optimal"
    assert res["objective"] == pytest.approx(0.05, abs=1e-9)


def test_variable_bounds():
    # max x + y, x + y <= 10, 2 <= x <= 3, 1 <= y <= 4  ->  7
    res = solve_lp([1, 1], [[1, 1]], [10], lb=[2, 1], ub=[3, 4])
    assert res["objective"] == pytest.approx(7.0)


def test_named_interface_and_presolve():
    # x3 never appears (zero column, zero cost) and the second row is empty.
    res = revised_simplex(["x1", "x2", "x3"], [3, 2, 0],
                          [[1, 1, 0], [0, 0, 0]], [4, 5])
    assert res["status"] == "optimal"
    assert res["objective"] == pytest.approx(12.0)
    assert res["solution"] == {"x1": 4.0, "x2": 0.0, "x3": 0.0}


def test_knapsack_integer_gap():
    # LP optimum is 22 (x = 2.2); the best integer point is x = 2 -> 20.
    c, A, b = [10, 6, 4], [[5, 4, 3]], [11]
    lp = solve_lp(c, A, b)
    ip = branch_and_bound(c, A, b)
    assert lp["objective"] == pytest.approx(22.0)
    assert ip["objective"] == pytest.approx(20.0)
    assert np.allclose(ip["x"], np.round(ip["x"]))


def test_integer_infeasible():
    # 2x = 1 has no integer solution.
    res = branch_and_bound([1.0], [[2.0], [-2.0]], [1.0, -1.0])
    assert res["status"] == "infeasible"


def test_mixed_integer_mask():
    # y is continuous, x integer: max x + y, 2x + y <= 5.5, y <= 1  -> x=2, y=1.5? (y<=1)
    c, A, b = [1.0, 1.0], [[2.0, 1.0], [0.0, 1.0]], [5.5, 1.0]
    res = branch_and_bound(c, A, b, integer_mask=[True, False])
    assert res["objective"] == pytest.approx(3.0)
    assert res["x"][0] == pytest.approx(2.0)
