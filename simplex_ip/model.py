"""
Small modeling layer: write a problem the way it appears in a textbook
(min/max, <=, >=, ==, upper bounds) and convert it to the solver's input
format.

Solver format ("standard form" used by the txt files)
-----------------------------------------------------
    maximize    c^T x
    subject to  A x <= b          (b may be negative)
                x >= 0

Conversion rules
----------------
* min f(x)         ->  max -f(x)       (obj_sign = -1, saved in meta.json)
* a^T x >= r       ->  -a^T x <= -r
* a^T x == r       ->  two rows:  a^T x <= r   and   -a^T x <= -r
* x_j <= u         ->  one extra row   x_j <= u
"""

from __future__ import annotations

import json
import os

import numpy as np

from .integer_programming import branch_and_bound
from .revised_simplex import solve_lp

SENSES = ("<=", ">=", "==")


def _fmt_num(v):
    """Short, lossless-enough number format for text files."""
    return "%.12g" % v


def _fmt_expr(coeffs):
    """Readable linear expression, e.g. '55 x1 + 60 x2 - 3 x3'."""
    parts = []
    for name, v in coeffs.items():
        if v == 0:
            continue
        sign = "-" if v < 0 else "+"
        mag = abs(v)
        term = name if mag == 1 else f"{_fmt_num(mag)} {name}"
        parts.append((sign, term))
    if not parts:
        return "0"
    first_sign, first_term = parts[0]
    text = ("-" if first_sign == "-" else "") + first_term
    for sign, term in parts[1:]:
        text += f" {sign} {term}"
    return text


class Model:
    """A linear (or integer linear) program in textbook form."""

    def __init__(self, name, title="", description=""):
        self.name = name
        self.title = title
        self.description = description
        self.var_names = []
        self._index = {}
        self.ub = []                       # None = no upper bound
        self.constraints = []              # (name, {var: coef}, sense, rhs)
        self.objective = {}
        self.sense = "max"
        self.integer_variant = set()       # variables that are integer in the
                                           # optional "integer variant"

    # ---- building ----------------------------------------------------------
    def add_var(self, name, ub=None):
        if name in self._index:
            raise ValueError(f"Duplicate variable name: {name}")
        self._index[name] = len(self.var_names)
        self.var_names.append(name)
        self.ub.append(ub)

    def add_vars(self, names, ub=None):
        for n in names:
            self.add_var(n, ub)

    def add_constraint(self, coeffs, sense, rhs, name=None):
        if sense not in SENSES:
            raise ValueError(f"sense must be one of {SENSES}")
        for v in coeffs:
            if v not in self._index:
                raise KeyError(f"Unknown variable in constraint: {v}")
        name = name or f"c{len(self.constraints) + 1}"
        self.constraints.append((name, dict(coeffs), sense, float(rhs)))

    def set_objective(self, coeffs, sense="max"):
        if sense not in ("max", "min"):
            raise ValueError("objective sense must be 'max' or 'min'")
        for v in coeffs:
            if v not in self._index:
                raise KeyError(f"Unknown variable in objective: {v}")
        self.objective = dict(coeffs)
        self.sense = sense

    def make_integer_variant(self, names=None):
        """Declare which variables are integer in the integer variant."""
        self.integer_variant = set(self.var_names if names is None else names)

    # ---- conversion --------------------------------------------------------
    def _vec(self, coeffs):
        v = np.zeros(len(self.var_names))
        for k, val in coeffs.items():
            v[self._index[k]] += val
        return v

    def to_standard_form(self):
        """Return dict(variables, c, A, b, row_names, integer_mask, obj_sign)."""
        rows, rhs, names = [], [], []
        for name, coeffs, sense, r in self.constraints:
            a = self._vec(coeffs)
            if sense == "<=":
                rows.append(a), rhs.append(r), names.append(name)
            elif sense == ">=":
                rows.append(-a), rhs.append(-r), names.append(f"{name}[>=]")
            else:
                rows.append(a), rhs.append(r), names.append(f"{name}[<=]")
                rows.append(-a), rhs.append(-r), names.append(f"{name}[>=]")
        for j, u in enumerate(self.ub):
            if u is not None:
                e = np.zeros(len(self.var_names))
                e[j] = 1.0
                rows.append(e), rhs.append(float(u))
                names.append(f"ub_{self.var_names[j]}")

        obj_sign = 1.0 if self.sense == "max" else -1.0
        return {
            "variables": tuple(self.var_names),
            "c": obj_sign * self._vec(self.objective),
            "A": np.array(rows, dtype=float).reshape(len(rows), len(self.var_names)),
            "b": np.array(rhs, dtype=float),
            "row_names": names,
            "integer_mask": np.array(
                [v in self.integer_variant for v in self.var_names]),
            "obj_sign": obj_sign,
        }

    # ---- text output -------------------------------------------------------
    def to_text(self):
        lines = [f"{'Maximize' if self.sense == 'max' else 'Minimize'}  "
                 f"{_fmt_expr(self.objective)}", "", "Subject to:"]
        for name, coeffs, sense, r in self.constraints:
            lines.append(f"  {name}: {_fmt_expr(coeffs)} {sense} {_fmt_num(r)}")
        bounded = [(n, u) for n, u in zip(self.var_names, self.ub) if u is not None]
        if bounded:
            lines.append("  " + ", ".join(f"{n} <= {_fmt_num(u)}" for n, u in bounded))
        lines.append("  all variables >= 0")
        return "\n".join(lines)

    # ---- file export -------------------------------------------------------
    def export(self, folder):
        """Write vars/obj/resource/tech(.txt) plus int.txt, rows.txt, meta.json."""
        os.makedirs(folder, exist_ok=True)
        sf = self.to_standard_form()

        def write(name, text):
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text if text.endswith("\n") else text + "\n")

        write("vars.txt", " ".join(sf["variables"]))
        write("obj.txt", " ".join(_fmt_num(v) for v in sf["c"]))
        write("resource.txt", " ".join(_fmt_num(v) for v in sf["b"]))
        write("tech.txt", "\n".join(
            " ".join(_fmt_num(v) for v in row) for row in sf["A"]))
        write("rows.txt", "\n".join(sf["row_names"]))
        if self.integer_variant:
            write("int.txt", " ".join("1" if f else "0" for f in sf["integer_mask"]))

        meta = {
            "name": self.name,
            "title": self.title,
            "objective_sense": self.sense,
            "obj_sign": sf["obj_sign"],
            "n_variables": len(self.var_names),
            "n_rows": len(sf["row_names"]),
            "has_integer_variant": bool(self.integer_variant),
        }
        write("meta.json", json.dumps(meta, indent=2))
        write("problem.txt", f"{self.title}\n{'=' * len(self.title)}\n\n"
                             f"{self.description}\n\n{self.to_text()}\n")

    # ---- solving directly from the model -----------------------------------
    def solve(self, integer=False, **bb_kwargs):
        """Solve and report in the ORIGINAL sense (min stays min)."""
        sf = self.to_standard_form()
        if integer:
            res = branch_and_bound(sf["c"], sf["A"], sf["b"],
                                   integer_mask=sf["integer_mask"], **bb_kwargs)
            x, obj = res["x"], res["objective"]
        else:
            res = solve_lp(sf["c"], sf["A"], sf["b"])
            x, obj = res["x"], res["objective"]
        return {
            "status": res["status"],
            "objective": None if obj is None else sf["obj_sign"] * obj,
            "values": None if x is None else dict(zip(sf["variables"], x)),
            "raw": res,
        }
