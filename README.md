# simplex-ip-solver

[![tests](https://github.com/YOUR_USERNAME/simplex-ip-solver/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR_USERNAME/simplex-ip-solver/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A **Revised Simplex** linear programming solver and a **Branch & Bound** integer programming
solver, written from scratch in Python with NumPy, together with a small modeling layer and
11 real-world optimization models (production, logistics, finance, staffing, advertising ...).

Everything is verified against scipy/HiGHS: **32 automated tests, 17 textbook problem runs and
500 random problems with identical optima.**

![benchmark](docs/benchmark.png)

## Highlights

* **Revised simplex** with an `O(m^2)` rank-one update of the basis inverse, vectorized pricing and
  ratio test, and periodic refactorization against rounding drift.
* **Two-phase method:** handles `>=` constraints, equalities, negative right-hand sides and
  variable bounds; detects *infeasible* and *unbounded* problems.
* **Anti-cycling:** Dantzig pricing that falls back to Bland's rule when degenerate pivots stall
  (tested on Beale's classic cycling example).
* **Branch & Bound** with best-first search, a rounding heuristic at every node, integer-objective
  pruning and mixed-integer support.
* **Modeling layer:** write `min/max`, `<=`, `>=`, `==` models in a few lines; export them as plain text files.
* Shadow prices (duals), constraint-violation checks and readable, fully commented code.

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/simplex-ip-solver.git
cd simplex-ip-solver
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[test,bench]"

python scripts/run_all.py --verify          # solve all 11 problems and cross-check with scipy
python scripts/run_problem.py problems/07_investment_planning --integer
pytest -q                                   # run the test suite
```

### Use it as a library

```python
from simplex_ip import Model

m = Model("demo")
m.add_vars(["x", "y"])
m.set_objective({"x": 5, "y": 4}, "max")
m.add_constraint({"x": 6, "y": 4}, "<=", 24, "machine")
m.add_constraint({"x": 1, "y": 2}, "<=", 6, "labor")
m.make_integer_variant()

print(m.solve())                 # LP relaxation  -> x = 3, y = 1.5, objective 21
print(m.solve(integer=True))     # integer        -> x = 4, y = 0,   objective 20
```

or call the engines directly with arrays:

```python
from simplex_ip import solve_lp, branch_and_bound

res = solve_lp(c, A, b)                          # max c.x  s.t.  A x <= b,  x >= 0
res = branch_and_bound(c, A, b, integer_mask=m)  # same, with integer variables
```

## Results

The 11 models come from the course material "L.P. Application Areas and Example Problems". Each
is stored in `problems/<name>/` as `vars.txt`, `obj.txt`, `resource.txt`, `tech.txt` (plus `int.txt`
for the integer variant). Full solutions: [docs/RESULTS.md](docs/RESULTS.md).

| # | Problem | Vars | Rows | LP optimum | Integer optimum | B&B nodes |
|---|---|---|---|---|---|---|
| 1 | Production Planning - Product Composition (max) | 5 | 3 | 65520 | 65520 | 1 |
| 2 | Distribution and Logistic Planning (min) | 30 | 7 | 3400000 | - | - |
| 3 | Currency Exchange Planning (max) | 25 | 10 | 3.597496765 | - | - |
| 4 | Personnel Scheduling (min) | 11 | 14 | 36600 | 36600 | 1 |
| 5 | Cash Flow Planning (max) | 20 | 27 | 519.5428785 | - | - |
| 6 | Production Planning - Production/Stock Balancing (min) | 20 | 35 | 91948.88889 | 91948.95 | 11 |
| 7 | Investment Planning (max) | 6 | 14 | 20444.44444 | 18000 | 15 |
| 8 | Job Assignment (min) | 42 | 19 | 83 | 83 | 1 |
| 9 | Advertising Planning (max) | 9 | 10 | 67968.09896 | 67100 | 541 |
| 10 | Production Planning - Assembly Line Balancing (max) | 7 | 5 | 556.5217391 | - | - |
| 11 | Agricultural Planning - A Feed Mix Problem (min) | 3 | 5 | 4554.309236 | - | - |

LP optimum = continuous model; integer optimum = integer variant (cashiers, units, ads, all-or-nothing
investments). Problem 6 keeps overtime hours continuous. All values match scipy/HiGHS.

Example run:

```text
$ python scripts/run_problem.py problems/07_investment_planning --integer
7. Investment Planning  (6 variables, 14 rows)

--- LP relaxation ---
Status    : optimal
Objective : 20444.444444   (maximize)
  x1       = 0.666667
  x2       = 1
  x3       = 0.833333
  x4       = 0.222222
  x5       = 0.777778

--- Integer variant (int.txt) ---
Status    : optimal
Objective : 18000.000000   (maximize)
B&B nodes : 15
  x1       = 1
  x2       = 1
  x3       = 1
```

Reading it: the relaxation "invests" 67% in project 1, but real projects are all-or-nothing. The integer
optimum drops from 20444 to 18000 by selecting projects 1, 2 and 3.

## Benchmark

On random dense LPs (n x n) the solver is quick because few pivots are needed; on harder integer
programs HiGHS pulls ahead as the search tree grows (4825 nodes on the 50x20 sample). Honest numbers and
caveats are in [docs/BENCHMARK.md](docs/BENCHMARK.md); regenerate with `python scripts/benchmark.py`.

## Project structure

```text
simplex-ip-solver/
├── simplex_ip/
│   ├── revised_simplex.py      # LP engine: revised simplex, two-phase, presolve
│   ├── integer_programming.py  # Branch & Bound
│   ├── model.py                # textbook-style modeling layer + file export
│   ├── textbook_models.py      # the 11 example models
│   └── runner.py               # load a problem folder, solve, report
├── scripts/                    # run_all, run_problem, build_problems, benchmark, generate_results
├── problems/                   # 11 models as input files
├── samples/                    # random 20x10, 30x15, 50x20 data sets
├── tests/                      # 32 tests (random vs scipy, textbook optima, edge cases)
└── docs/                       # HOW_IT_WORKS, RESULTS, BENCHMARK
```

## Input file format

Plain text, one file per component. Every problem describes `max c^T x  s.t.  A x <= b,  x >= 0`:

| File | Content |
|---|---|
| `vars.txt` | variable names, whitespace separated |
| `obj.txt` | objective coefficients `c` |
| `resource.txt` | right-hand sides `b` |
| `tech.txt` | matrix `A`, one row per line |
| `int.txt` | optional, 0/1 flag per variable (1 = integer) |

Minimization, `>=` and `=` constraints and bounds are converted automatically by the modeling layer
(see [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#7-modeling-layer)).

## Documentation

* [How it works](docs/HOW_IT_WORKS.md): algorithms, formulas, worked branch & bound example, code map
* [Results](docs/RESULTS.md): every optimal solution
* [Benchmark](docs/BENCHMARK.md): timings against scipy/HiGHS

## Limitations and next steps

Dense matrices, no warm start between branch and bound nodes, no cutting planes. A dual simplex warm start
is the planned next step.

## License

MIT, see [LICENSE](LICENSE).
