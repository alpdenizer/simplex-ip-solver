"""Random cross-checks against scipy/HiGHS (skipped if scipy is missing)."""

import numpy as np
import pytest

from simplex_ip import branch_and_bound, solve_lp

scipy_opt = pytest.importorskip("scipy.optimize")


def test_lp_with_bounds_and_negative_rhs():
    rng = np.random.default_rng(5)
    for _ in range(300):
        m, n = int(rng.integers(2, 10)), int(rng.integers(2, 10))
        A = rng.integers(-3, 6, (m, n)).astype(float)
        b = rng.integers(-5, 25, m).astype(float)
        c = rng.integers(-3, 9, n).astype(float)
        lb = rng.integers(0, 3, n).astype(float)
        ub = lb + rng.integers(0, 8, n)
        ub[rng.random(n) < 0.4] = np.inf

        ours = solve_lp(c, A, b, lb, ub)
        ref = scipy_opt.linprog(-c, A_ub=A, b_ub=b, method="highs",
                                bounds=list(zip(lb, [None if np.isinf(u) else u for u in ub])))
        if ref.status == 0:
            assert ours["status"] == "optimal"
            assert ours["objective"] == pytest.approx(-ref.fun, abs=1e-6)
        elif ref.status == 2:
            assert ours["status"] == "infeasible"
        elif ref.status == 3:
            assert ours["status"] == "unbounded"


def test_integer_programs():
    rng = np.random.default_rng(7)
    for _ in range(200):
        m, n = int(rng.integers(2, 8)), int(rng.integers(2, 9))
        A = rng.integers(0, 8, (m, n)).astype(float)
        b = rng.integers(5, 60, m).astype(float)
        c = rng.integers(1, 15, n).astype(float)
        ours = branch_and_bound(c, A, b)
        ref = scipy_opt.milp(-c, constraints=scipy_opt.LinearConstraint(A, -np.inf, b),
                             integrality=np.ones(n), bounds=scipy_opt.Bounds(0, np.inf),
                             options={"mip_rel_gap": 0})
        if ref.status == 0:
            assert ours["status"] == "optimal"
            assert ours["objective"] == pytest.approx(-ref.fun, abs=1e-6)
