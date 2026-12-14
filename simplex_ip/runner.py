"""
Solve one problem folder (vars.txt, obj.txt, resource.txt, tech.txt, ...).

Usage:
    python scripts/run_problem.py problems/04_personnel_scheduling
    python scripts/run_problem.py problems/04_personnel_scheduling --integer
    python scripts/run_problem.py my_folder --all-integer

* Without flags the LP relaxation is solved.
* --integer      also solves the integer variant described by int.txt
                 (1 = integer variable, 0 = continuous), if the file exists.
* --all-integer  forces every variable to be integer.

The text files always describe   max c^T x,  A x <= b,  x >= 0.
If meta.json says the original problem was a minimization, the printed
objective is converted back (it is the negative of the file objective).
"""

import json
import os
import sys
import time

import numpy as np

from .integer_programming import branch_and_bound
from .revised_simplex import read_matrix, read_vars, read_vector, solve_lp


def load_folder(folder):
    """Read all input files of a problem folder."""
    p = lambda name: os.path.join(folder, name)
    data = {
        "variables": read_vars(p("vars.txt")),
        "c": read_vector(p("obj.txt")),
        "b": read_vector(p("resource.txt")),
        "A": read_matrix(p("tech.txt")),
        "int_mask": None,
        "obj_sign": 1.0,
        "title": os.path.basename(os.path.normpath(folder)),
        "sense": "max",
    }
    if os.path.exists(p("int.txt")):
        data["int_mask"] = read_vector(p("int.txt")) > 0.5
    if os.path.exists(p("meta.json")):
        with open(p("meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        data["obj_sign"] = float(meta.get("obj_sign", 1.0))
        data["title"] = meta.get("title", data["title"])
        data["sense"] = meta.get("objective_sense", "max")
    return data


def max_violation(A, b, x):
    """Largest constraint violation of x (0 when x is feasible)."""
    return float(max(0.0, np.max(A @ x - b), np.max(-x)))


def solve_folder(data, integer=False, all_integer=False):
    """Solve a loaded problem. Returns dict(status, objective, x, seconds, ...)."""
    c, A, b = data["c"], data["A"], data["b"]
    t0 = time.time()
    if integer or all_integer:
        mask = np.ones(len(c), dtype=bool) if all_integer else data["int_mask"]
        res = branch_and_bound(c, A, b, integer_mask=mask)
        extra = {"nodes": res["nodes"], "lp_bound": res["lp_root"]}
    else:
        res = solve_lp(c, A, b)
        extra = {"iterations": res["iterations"]}
    seconds = time.time() - t0

    x = res["x"]
    obj = None if res["objective"] is None else data["obj_sign"] * res["objective"]
    return {"status": res["status"], "objective": obj, "x": x, "seconds": seconds,
            "violation": None if x is None else max_violation(A, b, x), **extra}


def print_result(data, label, r):
    print(f"\n--- {label} ---")
    print(f"Status    : {r['status']}")
    if r["objective"] is None:
        return
    print(f"Objective : {r['objective']:.6f}   ({data['sense']}imize)")
    print(f"Time      : {r['seconds']:.3f} s   max violation: {r['violation']:.2e}")
    if "nodes" in r:
        print(f"B&B nodes : {r['nodes']}")
    for name, v in zip(data["variables"], r["x"]):
        if abs(v) > 1e-9:
            print(f"  {name:<8} = {v:.6g}")


def main(argv):
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 1
    folder = argv[0]
    data = load_folder(folder)
    print(f"{data['title']}  ({len(data['variables'])} variables, "
          f"{data['A'].shape[0]} rows)")

    print_result(data, "LP relaxation", solve_folder(data))
    if "--all-integer" in argv:
        print_result(data, "Integer (all variables)", solve_folder(data, all_integer=True))
    elif "--integer" in argv:
        if data["int_mask"] is None:
            print("\n(no int.txt in this folder; use --all-integer)")
        else:
            print_result(data, "Integer variant (int.txt)", solve_folder(data, integer=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
