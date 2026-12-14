"""
Generate sample input files for the simplex / integer programming solvers.

Usage:  python generate_sample_data.py <folder> <n_variables> <n_resources> [seed]

Creates in <folder>:
    vars.txt      variable names (x1 x2 ...)
    obj.txt       profit per unit of each variable
    resource.txt  available amount of each resource (b)
    tech.txt      technology matrix, one row per resource, one column per variable
"""

import os
import sys

import numpy as np


def generate(folder, n, m, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)

    # ~70% of the entries are non-zero, integer usage between 1 and 9.
    A = rng.integers(1, 10, size=(m, n)) * (rng.random((m, n)) < 0.7)
    A[:, A.sum(axis=0) == 0] = 1                     # no unused product
    c = rng.integers(10, 60, size=n)
    # Each resource allows roughly 1/6 of the "make everything" demand, which
    # makes the LP optimum fractional (interesting for integer programming).
    b = np.maximum(A.sum(axis=1) * rng.integers(3, 8, size=m) + rng.integers(0, 20, size=m), 1)

    def save(name, arr, fmt="%d"):
        np.savetxt(os.path.join(folder, name), np.atleast_2d(arr), fmt=fmt)

    with open(os.path.join(folder, "vars.txt"), "w") as f:
        f.write(" ".join(f"x{j + 1}" for j in range(n)) + "\n")
    save("obj.txt", c)
    save("resource.txt", b)
    save("tech.txt", A)


if __name__ == "__main__":
    folder = sys.argv[1]
    n, m = int(sys.argv[2]), int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    generate(folder, n, m, seed)
    print(f"Wrote {n} variables x {m} resources to {folder}/")
