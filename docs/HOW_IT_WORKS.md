# How it works

This document explains the algorithms in `simplex_ip/` and where each idea lives in the code.

1. [Problem form](#1-problem-form)
2. [Revised simplex](#2-revised-simplex)
3. [Two-phase method](#3-two-phase-method-negative-b-and-bounds)
4. [Degeneracy and cycling](#4-degeneracy-and-cycling)
5. [Branch and bound](#5-branch-and-bound)
6. [Worked example](#6-worked-example)
7. [Modeling layer](#7-modeling-layer)
8. [How correctness is checked](#8-how-correctness-is-checked)
9. [Limitations](#9-limitations)

## 1. Problem form

Every solver works on

```
maximize    c^T x
subject to  A x <= b        (b may have any sign)
            lb <= x <= ub   (default 0 <= x < infinity)
```

Adding one slack variable per row turns `A x <= b` into the equality system
`[A | I] [x; s] = b`. The columns of `[A | I]` are called *columns*, a choice of `m`
linearly independent columns is a *basis* `B`, and the basic solution is `x_B = B^-1 b`.
The simplex method walks from basis to neighbouring basis, always improving `c^T x`.

## 2. Revised simplex

The textbook tableau method updates the whole `m x (n+m)` table at every pivot. The
*revised* method keeps only `B^-1` and recomputes what it needs from the original data.
One iteration (`_simplex_loop` in `revised_simplex.py`):

| Step | Formula | Code |
|---|---|---|
| Multipliers (duals) | `y^T = c_B^T B^-1` | `y = c_ext[basis] @ B_inv` |
| Reduced costs | `r_j = c_j - y^T A_j` | `reduced = c_ext - y @ A_ext` |
| Optimality test | stop if every `r_j <= 0` | `candidates.size == 0` |
| Entering column | largest `r_j` (Dantzig) | `argmax(reduced[candidates])` |
| Direction | `d = B^-1 A_j` | `d = B_inv @ A_ext[:, entering]` |
| Ratio test | `theta = min x_B[i] / d[i]` over `d[i] > 0` | vectorized `ratios` |
| Unbounded test | no `d[i] > 0` | status `"unbounded"` |
| Update | rank-one update of `B^-1` | `_pivot` |

**Why it is fast.** After a pivot only one column of the basis changes, so the new inverse is
a rank-one modification of the old one:

```
pivot_row = B_inv[leaving] / d[leaving]
B_inv    -= outer(d, pivot_row)
B_inv[leaving] = pivot_row
```

That costs `O(m^2)` instead of the `O(m^3)` of solving or inverting from scratch (a naive
implementation re-solves several linear systems per iteration). Pricing and the ratio test
are vectorized NumPy expressions. Every 50 iterations `B^-1` is recomputed from the
original columns so rounding errors cannot accumulate (`REFACTOR_EVERY`).

The final `y` are the **shadow prices** of the constraints and are returned as `duals`.

## 3. Two-phase method (negative `b` and bounds)

The slack basis (`x = 0`, `s = b`) is only feasible when `b >= 0`. Constraints such as
`a x >= r` become `-a x <= -r` with a negative right-hand side, and branch and bound adds
bounds like `x_j >= 4`. `solve_lp` handles this in four steps:

1. **Shift lower bounds:** substitute `x = lb + x'` so that `x' >= 0`; this changes `b` to `b - A lb`.
2. **Upper bounds** become extra rows `x'_j <= ub_j - lb_j`.
3. **Phase I:** every row with `b_i < 0` is multiplied by -1 and receives an artificial
   variable. Maximizing `-sum(artificials)` from the artificial basis finds a feasible
   point; if the optimum is below zero the problem is **infeasible**.
   Artificials left in the basis at level zero are pivoted out (or the row is redundant).
4. **Phase II:** optimize the real objective from that basis. Artificial columns may never
   re-enter (`allowed` mask).

## 4. Degeneracy and cycling

A pivot with step length zero (a *degenerate* pivot) does not improve the objective, and with
unlucky tie-breaking the algorithm can return to a previous basis forever (Beale's example
in `tests/test_edge_cases.py` is the classic case). The solver counts consecutive
degenerate pivots; after `STALL_LIMIT = 20` it switches from Dantzig to **Bland's rule**
(smallest index enters, smallest index leaves), which provably cannot cycle.
When ratio-test ties occur and Bland is off, the largest pivot element is chosen for
numerical stability.

## 5. Branch and bound

For an integer program the LP *relaxation* (drop integrality) gives an upper bound on the optimum
of a maximization. If the relaxed solution has a fractional `x_j = v`, split the problem in two:

```
left child:   x_j <= floor(v)
right child:  x_j >= ceil(v)
```

Every integer solution lives in exactly one child. `branch_and_bound` in `integer_programming.py`:

* **Best-first search** with a heap keyed by the LP bound. When the best open bound cannot beat
  the incumbent (best integer solution so far), the incumbent is *proven* optimal.
* **Children solved on creation.** A child that is infeasible, or whose bound is no better than the
  incumbent, is discarded immediately and never stored.
* **Rounding heuristic** at every node: `floor(x)` is tried as a candidate. For `<=` constraints with
  non-negative coefficients it is always feasible, so a good incumbent exists from the first node.
* **Integer-objective cut:** if all objective coefficients are integers and every variable with a
  non-zero coefficient is integer, the optimum is an integer, so a node with bound `< incumbent + 1`
  cannot improve and is pruned.
* **Most fractional variable** is branched on (fractional part closest to 0.5).
* **Bounds only:** nodes carry `lb`/`ub` vectors; the matrix `A` is never copied or changed.
* Mixed problems are supported through `integer_mask`; limits via `time_limit` and `node_limit`.

## 6. Worked example

```
maximize    5x + 4y
subject to  6x + 4y <= 24
             x + 2y <= 6
            x, y >= 0 and integer
```

| Node | Extra bounds | LP solution | Bound |
|---|---|---|---|
| root | - | x = 3, y = 1.5 | 21 |
| A | y <= 1 | x = 3.333, y = 1 | 20.67 |
| B | y >= 2 | x = 2, y = 2 (integer) | 18 |
| A1 | y <= 1, x <= 3 | x = 3, y = 1 (integer) | 19 |
| A2 | y <= 1, x >= 4 | x = 4, y = 0 (integer) | **20** |

Rounding the root gives the incumbent 19 immediately; node A2 improves it to 20. Every other
open node has bound at most 20 (and the integer-objective cut needs 21), so the search ends
with 5 LP solves and the proven optimum **x = 4, y = 0, objective 20**. You can watch it with
`branch_and_bound(c, A, b, verbose=True)`.

## 7. Modeling layer

`simplex_ip/model.py` lets you write a problem the way a textbook does and converts it:

| Textbook | Solver form |
|---|---|
| `min f(x)` | `max -f(x)` (the sign is remembered and undone when reporting) |
| `a x >= r` | `-a x <= -r` |
| `a x = r` | `a x <= r` and `-a x <= -r` |
| `x_j <= u` | one extra row |

`simplex_ip/textbook_models.py` uses it to define the 11 example problems, and
`Model.export(folder)` writes them as `vars.txt`, `obj.txt`, `resource.txt`, `tech.txt`
(plus `int.txt`, `rows.txt`, `meta.json`, `problem.txt`).

## 8. How correctness is checked

* `tests/test_random_vs_scipy.py`: 300 random LPs (bounds, negative `b`, infeasible and unbounded
  cases) and 200 random integer programs compared with scipy/HiGHS.
* `tests/test_textbook_problems.py`: the 11 models must reproduce known optima; exported files
  must give the same answer as the in-memory model.
* `tests/test_edge_cases.py`: infeasible, unbounded, Beale's cycling example, bounds, presolve,
  integer gap, integer-infeasible and mixed-integer cases.
* Every solution is checked for constraint violation in `runner.solve_folder`.
* `scripts/run_all.py --verify` cross-checks all 17 runs with scipy using `mip_rel_gap = 0`
  (scipy's default 1e-4 gap can stop at a slightly worse solution; this happened on problem 6).

## 9. Limitations

* Dense NumPy matrices; there is no sparse LU factorization, so very large sparse models are out of reach.
* No warm start: each branch and bound node solves its LP from scratch. A dual simplex warm start is the
  natural next step and would remove most of the gap to HiGHS on larger integer programs.
* No cutting planes or advanced presolve; variable selection is simple most-fractional branching.
* Only linear programs; variables are non-negative (shift or split them to model free variables).
