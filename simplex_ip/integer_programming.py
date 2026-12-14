"""
Integer Linear Programming by Branch and Bound
==============================================

Solves

    maximize    c^T x
    subject to  A x <= b
                x >= 0,  x_j integer for j in the integer set
                (optionally x <= ub)

The LP relaxation of every node is solved with the revised simplex
(``solve_lp`` from revised_simplex.py).

Design choices (for speed and correctness)
------------------------------------------
* Best-first search (largest LP bound first, deeper nodes win ties): the
  first time the best open bound cannot beat the incumbent, the answer is
  proven optimal.
* Every node's LP is solved when the node is CREATED, so hopeless children
  are never even stored.
* Rounding heuristic at every node: floor(x) is tried as an incumbent. With
  "<=" constraints and A >= 0 it is always feasible, so a good incumbent
  exists from the very first node and pruning starts early.
* Integer-objective cut: if all objective coefficients are integers and every
  variable with a non-zero coefficient is an integer variable, the optimum is
  an integer, so a node whose bound is < incumbent + 1 is pruned.
* Most-fractional branching variable.
* Branching only changes variable bounds (lb/ub arrays), the original
  matrix A is never modified.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time

import numpy as np

from .revised_simplex import read_matrix, read_vars, read_vector, solve_lp

INT_TOL = 1e-6      # |x - round(x)| below this counts as integer
FEAS_TOL = 1e-7     # constraint violation allowed when checking a candidate


def _is_feasible(x, A, b, lb, ub):
    """Check a candidate point against all constraints and bounds."""
    return (np.all(x >= lb - FEAS_TOL) and np.all(x <= ub + FEAS_TOL)
            and np.all(A @ x <= b + FEAS_TOL))


def branch_and_bound(c, A, b, integer_mask=None, ub=None,
                     time_limit=120.0, node_limit=500_000, verbose=False):
    """
    Maximize c^T x  s.t.  A x <= b,  0 <= x <= ub,  x_j integer where
    integer_mask[j] is True (default: all variables are integer).

    Returns a dict with:
        status     : "optimal" | "infeasible" | "unbounded" | "limit_reached"
        objective  : best integer-feasible objective found (or None)
        x          : the corresponding solution (or None)
        best_bound : best proven upper bound on the optimum
        nodes      : number of LP relaxations solved
        lp_root    : objective of the LP relaxation (for comparison)
    """
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = A.shape

    is_int = np.ones(n, dtype=bool) if integer_mask is None \
        else np.asarray(integer_mask, dtype=bool)
    ub0 = np.full(n, np.inf) if ub is None else np.asarray(ub, dtype=float)
    lb0 = np.zeros(n)

    # Integer-objective cut: step of 1 between possible objective values.
    obj_is_integral = bool(
        np.all(np.abs(c - np.round(c)) < 1e-12)
        and np.all(is_int | (np.abs(c) < 1e-12)))

    start = time.time()
    state = {"obj": -math.inf, "x": None, "nodes": 0}

    def can_improve(bound):
        """Could a node with this LP bound still beat the incumbent?"""
        if obj_is_integral:
            return math.floor(bound + 1e-6) >= state["obj"] + 1.0 - 1e-9
        return bound > state["obj"] + 1e-9

    def try_incumbent(x):
        """Accept x as the new incumbent if it is feasible and better."""
        if x is None:
            return
        x = x.copy()
        x[is_int] = np.round(x[is_int])
        val = float(c @ x)
        if val > state["obj"] + 1e-9 and _is_feasible(x, A, b, lb0, ub0):
            state["obj"], state["x"] = val, x
            if verbose:
                print(f"  new incumbent {val:.6g}  (nodes: {state['nodes']})")

    def solve_node(lb, ub_):
        state["nodes"] += 1
        return solve_lp(c, A, b, lb, ub_)

    # ---------------- root relaxation --------------------------------------
    root = solve_node(lb0, ub0)
    if root["status"] == "infeasible":
        return {"status": "infeasible", "objective": None, "x": None,
                "best_bound": None, "nodes": 1, "lp_root": None}
    if root["status"] != "optimal":
        return {"status": "unbounded" if root["status"] == "unbounded"
                else "limit_reached", "objective": None, "x": None,
                "best_bound": None, "nodes": 1, "lp_root": None}

    heap, counter = [], itertools.count()

    def handle(lb, ub_, res, depth):
        """Process a solved node: update incumbent, push if branchable."""
        x = res["x"]
        # Rounding heuristic: floor all integer variables.
        xr = x.copy()
        xr[is_int] = np.floor(xr[is_int] + INT_TOL)
        try_incumbent(xr)

        frac = np.abs(x - np.round(x))
        frac[~is_int] = 0.0
        if frac.max() <= INT_TOL:                  # already integer: a leaf
            try_incumbent(x)
            return
        if can_improve(res["objective"]):
            heapq.heappush(heap, (-res["objective"], -depth, next(counter),
                                  lb, ub_, x))

    handle(lb0, ub0, root, 0)

    # ---------------- main loop --------------------------------------------
    status = "optimal"
    while heap:
        neg_bound, neg_depth, _, lb, ub_, x = heapq.heappop(heap)
        bound = -neg_bound

        if not can_improve(bound):                 # best-first: all others too
            heap.clear()
            break
        if time.time() - start > time_limit or state["nodes"] >= node_limit:
            heapq.heappush(heap, (neg_bound, neg_depth, next(counter),
                                  lb, ub_, x))
            status = "limit_reached"
            break

        # Most fractional integer variable.
        frac = np.abs(x - np.round(x))
        frac[~is_int] = 0.0
        j = int(np.argmax(frac))
        v = x[j]

        # Two children: x_j <= floor(v)  and  x_j >= ceil(v).
        for new_lb, new_ub in (
            (lb, np.where(np.arange(n) == j, math.floor(v), ub_)),
            (np.where(np.arange(n) == j, math.ceil(v), lb), ub_),
        ):
            res = solve_node(new_lb, new_ub)
            if res["status"] == "optimal" and can_improve(res["objective"]):
                handle(new_lb, new_ub, res, -neg_depth + 1)

    # Best proven bound: the better of incumbent and the best open node.
    open_bound = max((-h[0] for h in heap), default=-math.inf)
    best_bound = max(open_bound, state["obj"])

    if state["x"] is None:
        return {"status": "infeasible" if status == "optimal" else status,
                "objective": None, "x": None, "best_bound": None,
                "nodes": state["nodes"], "lp_root": root["objective"]}

    return {"status": status, "objective": state["obj"], "x": state["x"],
            "best_bound": best_bound, "nodes": state["nodes"],
            "lp_root": root["objective"]}


# ----------------------------------------------------------------------------
# Command-line entry point:  python -m simplex_ip.integer_programming [folder]
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import sys

    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    variables = read_vars(os.path.join(folder, "vars.txt"))
    c = read_vector(os.path.join(folder, "obj.txt"))
    b = read_vector(os.path.join(folder, "resource.txt"))
    A = read_matrix(os.path.join(folder, "tech.txt"))

    # Optional int.txt: one 0/1 flag per variable (1 = integer). Default: all.
    int_path = os.path.join(folder, "int.txt")
    mask = read_vector(int_path) > 0.5 if os.path.exists(int_path) else None

    t0 = time.time()
    res = branch_and_bound(c, A, b, integer_mask=mask, verbose=True)
    elapsed = time.time() - t0

    print()
    print("Status          :", res["status"])
    print("LP relaxation   :", res["lp_root"])
    print("Integer optimum :", res["objective"])
    print("Best bound      :", res["best_bound"])
    print("LP nodes solved :", res["nodes"])
    print(f"Time            : {elapsed:.3f} s")
    if res["x"] is not None:
        for name, value in zip(variables, res["x"]):
            if abs(value) > 1e-9:
                print(f"  {name} = {int(round(value))}")
