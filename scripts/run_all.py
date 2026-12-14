"""
Solve every problem folder in problems/ and print a summary table.

Usage:
    python scripts/run_all.py            # solve everything
    python scripts/run_all.py --verify   # also cross-check with scipy (if installed)
"""

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from simplex_ip.runner import load_folder, solve_folder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scipy_reference(data, integer):
    """Reference optimum from scipy/HiGHS (None if unavailable or not optimal)."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:
        return None
    c, A, b = data["c"], data["A"], data["b"]
    integrality = (data["int_mask"].astype(int) if integer
                   else np.zeros(len(c), dtype=int))
    # mip_rel_gap=0: scipy's default 1e-4 gap may stop at a slightly worse solution.
    s = milp(-c, constraints=LinearConstraint(A, -np.inf, b),
             integrality=integrality, bounds=Bounds(0, np.inf),
             options={"mip_rel_gap": 0})
    return None if s.status != 0 else data["obj_sign"] * (-s.fun)


def main(argv):
    verify = "--verify" in argv
    folders = sorted(glob.glob(os.path.join(ROOT, "problems", "*", "")))
    if not folders:
        print("No problems found. Run:  python scripts/build_problems.py")
        return 1

    header = f"{'problem':<34}{'type':<9}{'status':<10}{'objective':>16}{'time(s)':>9}"
    if verify:
        header += f"{'scipy':>16}{'match':>7}"
    print(header)
    print("-" * len(header))

    failures = 0
    for folder in folders:
        data = load_folder(folder)
        runs = [("LP", False)] + ([("integer", True)] if data["int_mask"] is not None else [])
        for label, integer in runs:
            r = solve_folder(data, integer=integer)
            obj = "-" if r["objective"] is None else f"{r['objective']:.6f}"
            line = (f"{os.path.basename(os.path.normpath(folder)):<34}{label:<9}"
                    f"{r['status']:<10}{obj:>16}{r['seconds']:>9.3f}")
            if verify:
                ref = scipy_reference(data, integer)
                ok = (ref is None and r["objective"] is None) or (
                    ref is not None and r["objective"] is not None
                    and abs(ref - r["objective"]) <= 1e-7 * (1 + abs(ref)))
                failures += not ok
                ref_txt = "-" if ref is None else format(ref, ".6f")
                line += f"{ref_txt:>16}{'OK' if ok else 'DIFF':>7}"
            print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
