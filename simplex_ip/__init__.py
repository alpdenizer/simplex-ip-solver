"""
simplex_ip - a from-scratch Revised Simplex and Branch & Bound solver.

Public API
----------
solve_lp            general LP solver (bounds, any sign of b, two-phase)
revised_simplex     classic interface with named variables and presolve
branch_and_bound    integer / mixed-integer linear programming
Model               write problems in textbook form (min/max, <=, >=, ==)
"""

from .integer_programming import branch_and_bound
from .model import Model
from .revised_simplex import (read_matrix, read_vars, read_vector,
                              revised_simplex, solve_lp)

__version__ = "1.0.0"
__all__ = ["solve_lp", "revised_simplex", "branch_and_bound", "Model",
           "read_vars", "read_vector", "read_matrix", "__version__"]
