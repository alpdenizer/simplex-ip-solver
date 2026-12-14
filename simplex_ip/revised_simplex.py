"""
Revised Simplex Method (maximization form)
==========================================

Solves the linear program

    maximize    c^T x
    subject to  A x <= b
                lb <= x <= ub        (default: 0 <= x < +inf)

Two entry points are provided:

* ``revised_simplex(variables, c, A, b)``
      Classic interface (x >= 0, named variables, presolve).
      Used by the command line script.

* ``solve_lp(c, A, b, lb, ub)``
      General interface with variable bounds and any sign of b.
      This is the engine used by the integer solver (branch and bound).

Why it is fast
--------------
* The basis inverse B^-1 is MAINTAINED and updated with an O(m^2) rank-one
  update at every pivot (no linear system is re-solved from scratch).
* Pricing and the ratio test are fully vectorized with NumPy.
* B^-1 is rebuilt from scratch every REFACTOR_EVERY iterations so that
  floating-point error cannot accumulate.

Why it is robust
----------------
* Two-phase method: Phase I finds a feasible basis when some b_i < 0
  (this happens in branch and bound when a lower bound is added).
* Dantzig pricing, with an automatic switch to Bland's rule when degenerate
  pivots stall, so the algorithm can never cycle forever.
* Infeasible and unbounded problems are detected and reported.
"""

from __future__ import annotations

import numpy as np

TOL = 1e-9             # numerical tolerance for "zero / positive"
REFACTOR_EVERY = 50    # recompute B^-1 from scratch this often
STALL_LIMIT = 20       # consecutive degenerate pivots before using Bland's rule


# ----------------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------------
def read_vars(path):
    """Read whitespace-separated variable names from a text file."""
    with open(path, "r", encoding="utf-8") as f:
        return tuple(f.read().split())


def read_vector(path):
    """Read a whitespace-separated numeric vector from a text file."""
    return np.loadtxt(path, dtype=float, ndmin=1).ravel()


def read_matrix(path):
    """Read a numeric matrix (one row per line); blank lines are ignored."""
    return np.loadtxt(path, dtype=float, ndmin=2)


# ----------------------------------------------------------------------------
# Presolve
# ----------------------------------------------------------------------------
def presolve(variables, c, A, b):
    """
    Remove useless rows and columns.

    * A row with only zero coefficients is dropped when 0 <= b_i holds.
      (If b_i < 0 the row is kept so that Phase I reports infeasibility.)
    * A column with only zero coefficients AND zero cost is dropped
      (the variable cannot influence anything, so it stays 0).

    Returns the reduced problem plus the indices of the kept columns, so the
    final answer can be mapped back to the original variables.
    """
    keep_rows = np.any(np.abs(A) > TOL, axis=1) | (b < -TOL)
    A_active = A[keep_rows]
    keep_cols = np.any(np.abs(A_active) > TOL, axis=0) | (np.abs(c) > TOL)

    kept_idx = np.flatnonzero(keep_cols)
    new_vars = tuple(variables[j] for j in kept_idx)
    return new_vars, c[keep_cols], A_active[:, keep_cols], b[keep_rows], kept_idx


# ----------------------------------------------------------------------------
# Low-level pieces
# ----------------------------------------------------------------------------
def _pivot(B_inv, x_B, d, leaving):
    """
    Update B^-1 and x_B in place after variable `leaving` (a basis POSITION)
    leaves the basis. `d = B^-1 A_entering`. Cost: O(m^2).
    """
    pivot = d[leaving]
    pivot_row = B_inv[leaving] / pivot
    B_inv -= np.outer(d, pivot_row)
    B_inv[leaving] = pivot_row

    theta = x_B[leaving] / pivot
    x_B -= theta * d
    x_B[leaving] = theta
    x_B[np.abs(x_B) < TOL] = 0.0           # remove tiny numerical noise


def _simplex_loop(A_ext, c_ext, b, basis, allowed, max_iter):
    """
    Core revised simplex loop on the standard form  A_ext x = b,  x >= 0,
    maximizing c_ext^T x, starting from a FEASIBLE `basis` (modified in place).

    allowed : boolean mask of columns that may enter the basis.

    Returns (status, iterations, B_inv, x_B, y) where y are the simplex
    multipliers (duals) of the final basis.
    """
    m, n_tot = A_ext.shape
    in_basis = np.zeros(n_tot, dtype=bool)
    in_basis[basis] = True

    B_inv = np.linalg.inv(A_ext[:, basis])
    x_B = B_inv @ b
    x_B[np.abs(x_B) < TOL] = 0.0

    use_bland = False
    stall = 0

    for iteration in range(max_iter):
        # Periodic refactorization (numerical hygiene).
        if iteration and iteration % REFACTOR_EVERY == 0:
            B_inv = np.linalg.inv(A_ext[:, basis])
            x_B = B_inv @ b
            x_B[np.abs(x_B) < TOL] = 0.0

        # Pricing: reduced cost r_j = c_j - y^T A_j,  with  y^T = c_B^T B^-1.
        y = c_ext[basis] @ B_inv
        reduced = c_ext - y @ A_ext
        reduced[in_basis | ~allowed] = 0.0
        candidates = np.flatnonzero(reduced > TOL)

        if candidates.size == 0:           # no improving column -> optimal
            return "optimal", iteration, B_inv, x_B, y

        if use_bland:                      # Bland: smallest index (anti-cycling)
            entering = candidates[0]
        else:                              # Dantzig: largest reduced cost
            entering = candidates[np.argmax(reduced[candidates])]

        # Direction d = B^-1 A_entering.
        d = B_inv @ A_ext[:, entering]
        positive = d > TOL
        if not positive.any():             # nothing limits the increase
            return "unbounded", iteration, B_inv, x_B, y

        # Minimum ratio test (vectorized).
        ratios = np.full(m, np.inf)
        ratios[positive] = x_B[positive] / d[positive]
        min_ratio = ratios.min()
        ties = np.flatnonzero(ratios <= min_ratio + TOL)

        if use_bland:                      # Bland: smallest variable index leaves
            leaving = ties[np.argmin(basis[ties])]
        else:                              # otherwise take the largest pivot
            leaving = ties[np.argmax(d[ties])]

        # Degeneracy tracking: too many zero-length steps -> switch to Bland.
        stall = stall + 1 if min_ratio <= TOL else 0
        use_bland = stall >= STALL_LIMIT

        _pivot(B_inv, x_B, d, leaving)
        in_basis[basis[leaving]] = False
        in_basis[entering] = True
        basis[leaving] = entering

    return "max_iter_reached", max_iter, B_inv, x_B, c_ext[basis] @ B_inv


# ----------------------------------------------------------------------------
# General LP solver (bounds + any sign of b, two-phase)
# ----------------------------------------------------------------------------
def solve_lp(c, A, b, lb=None, ub=None, max_iter=None):
    """
    Solve  max c^T x  s.t.  A x <= b,  lb <= x <= ub.

    Returns a dict with keys:
        status     : "optimal" | "infeasible" | "unbounded" | "max_iter_reached"
        objective  : optimal value (or None)
        x          : numpy array with the solution (or None)
        duals      : shadow prices of the m original constraints (or None)
        iterations : total number of pivots (Phase I + Phase II)
    """
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = A.shape

    lb = np.zeros(n) if lb is None else np.asarray(lb, dtype=float)
    ub = np.full(n, np.inf) if ub is None else np.asarray(ub, dtype=float)

    def fail(status, its=0):
        return {"status": status, "objective": None, "x": None,
                "duals": None, "iterations": its}

    if np.any(lb > ub + TOL):
        return fail("infeasible")

    # Shift variables: x = lb + x',  x' >= 0.   Upper bounds become extra rows.
    b_s = b - A @ lb
    finite = np.flatnonzero(np.isfinite(ub))
    if finite.size:
        U = np.zeros((finite.size, n))
        U[np.arange(finite.size), finite] = 1.0
        A_s = np.vstack([A, U])
        b_s = np.concatenate([b_s, ub[finite] - lb[finite]])
    else:
        A_s = A
    M = A_s.shape[0]

    # Rows with negative right-hand side are multiplied by -1; they then need
    # an artificial variable to start from a feasible basis (Phase I).
    sign = np.where(b_s < 0.0, -1.0, 1.0)
    neg = np.flatnonzero(sign < 0)
    k_art = neg.size
    b_f = np.maximum(b_s * sign, 0.0)

    art_block = np.zeros((M, k_art))
    art_block[neg, np.arange(k_art)] = 1.0
    # Columns: [ x' (n) | slacks (M) | artificials (k_art) ]
    A_ext = np.hstack([A_s * sign[:, None], np.diag(sign), art_block])
    slack0, art0 = n, n + M

    basis = np.arange(slack0, slack0 + M)          # slack basis for b >= 0 rows
    basis[neg] = art0 + np.arange(k_art)           # artificial for b < 0 rows
    n_tot = A_ext.shape[1]

    max_iter = max_iter or 50 * (M + n_tot)
    total_its = 0

    # ---------------- Phase I: drive the artificial variables to zero -------
    if k_art:
        c1 = np.zeros(n_tot)
        c1[art0:] = -1.0
        status, its, B_inv, x_B, _ = _simplex_loop(
            A_ext, c1, b_f, basis, np.ones(n_tot, dtype=bool), max_iter)
        total_its += its
        if status == "max_iter_reached":
            return fail(status, total_its)
        if c1[basis] @ x_B < -1e-7 * (1.0 + np.max(np.abs(b_f))):
            return fail("infeasible", total_its)

        # Pivot remaining (zero-level) artificials out of the basis. If a row
        # has no usable column it is redundant and the artificial stays at 0.
        for pos in range(M):
            if basis[pos] >= art0:
                row = B_inv[pos] @ A_ext[:, :art0]
                j = int(np.argmax(np.abs(row)))
                if abs(row[j]) > 1e-9:
                    x_B[pos] = 0.0
                    _pivot(B_inv, x_B, B_inv @ A_ext[:, j], pos)
                    basis[pos] = j

    # ---------------- Phase II: optimize the real objective -----------------
    c2 = np.zeros(n_tot)
    c2[:n] = c
    allowed = np.ones(n_tot, dtype=bool)
    allowed[art0:] = False                       # artificials may never re-enter
    status, its, B_inv, x_B, y = _simplex_loop(
        A_ext, c2, b_f, basis, allowed, max_iter)
    total_its += its

    if status != "optimal":
        return fail(status, total_its)

    x = lb.copy()
    for pos, idx in enumerate(basis):
        if idx < n:
            x[idx] += max(0.0, x_B[pos])

    return {
        "status": "optimal",
        "objective": float(c @ x),
        "x": x,
        "duals": (y * sign)[:m],
        "iterations": total_its,
    }


# ----------------------------------------------------------------------------
# Classic interface (x >= 0, b >= 0, with presolve and named variables)
# ----------------------------------------------------------------------------
def revised_simplex(variables, c, A, b, max_iter=None):
    """
    Revised Simplex for  max c^T x  s.t.  A x <= b,  x >= 0  (any sign of b).

    Returns a dict with:
        status     : "optimal" | "infeasible" | "unbounded" | "max_iter_reached"
        objective  : optimal value (or None)
        solution   : {variable_name: value} for ALL original variables
        duals      : shadow price of each remaining constraint
        iterations : number of pivots performed
    """
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    # ---- validation --------------------------------------------------------
    if A.ndim != 2:
        raise ValueError("A must be a 2-D matrix.")
    if A.shape[1] != len(variables) or len(c) != len(variables):
        raise ValueError(
            f"Size mismatch: {len(variables)} variables, {len(c)} costs, "
            f"A has {A.shape[1]} columns.")
    if A.shape[0] != len(b):
        raise ValueError(f"A has {A.shape[0]} rows but b has {len(b)} entries.")

    original_vars = tuple(variables)
    solution = {name: 0.0 for name in original_vars}   # removed vars stay 0

    new_vars, c_r, A_r, b_r, kept_idx = presolve(original_vars, c, A, b)

    # Nothing left to optimize (everything removed by presolve).
    if A_r.shape[0] == 0 or A_r.shape[1] == 0:
        if np.any(b_r < -TOL):
            return {"status": "infeasible", "objective": None,
                    "solution": None, "duals": None, "iterations": 0}
        if np.any(c_r > TOL):
            return {"status": "unbounded", "objective": None,
                    "solution": None, "duals": None, "iterations": 0}
        return {"status": "optimal", "objective": 0.0, "solution": solution,
                "duals": np.zeros(A_r.shape[0]), "iterations": 0}

    res = solve_lp(c_r, A_r, b_r, max_iter=max_iter)
    if res["status"] != "optimal":
        return {"status": res["status"], "objective": None, "solution": None,
                "duals": None, "iterations": res["iterations"]}

    for local_j, value in enumerate(res["x"]):
        solution[original_vars[kept_idx[local_j]]] = float(value)

    return {"status": "optimal", "objective": res["objective"],
            "solution": solution, "duals": res["duals"],
            "iterations": res["iterations"]}


# ----------------------------------------------------------------------------
# Command-line entry point:  python -m simplex_ip.revised_simplex [folder_with_txt_files]
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import sys

    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    variables = read_vars(os.path.join(folder, "vars.txt"))
    c = read_vector(os.path.join(folder, "obj.txt"))
    b = read_vector(os.path.join(folder, "resource.txt"))
    A = read_matrix(os.path.join(folder, "tech.txt"))

    result = revised_simplex(variables, c, A, b)
    print("Status    :", result["status"])
    print("Objective :", result["objective"])
    print("Iterations:", result["iterations"])
    if result["solution"]:
        for name, value in result["solution"].items():
            print(f"  {name} = {value:.6g}")
