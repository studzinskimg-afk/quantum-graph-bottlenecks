"""Approximate a Boolean readout by an affine function of the input signs.

Enumerate balanced truth tables through three bits and test selected
examples through eight bits. D is the minimax error of the affine fit.
E also requires the fit to stay in [-1,1] at every vertex. These checks
concern diagonal examples and use floating-point linear programming.
"""

from _output import output_file
import json
from itertools import combinations, product
import numpy as np
from scipy.optimize import linprog


def distance(x, a, bounded):
    # Optimise max|b0 + b.x - a(x)|, optionally requiring all estimates in [-1,1].
    design = np.column_stack((np.ones(len(x)), x))
    signed = np.vstack((design, -design))
    matrix = np.column_stack((signed, -np.ones(2 * len(x))))
    rhs = np.r_[a, -a]
    if bounded:
        matrix = np.vstack((matrix, np.column_stack((signed, np.zeros(len(signed))))))
        rhs = np.r_[rhs, np.ones(len(signed))]
    objective = np.zeros(matrix.shape[1])
    objective[-1] = 1
    sol = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=(None, None), method="highs")
    assert sol.success
    return sol.fun


def readout(x, a):
    assert a.sum() == 0 and np.all(abs(a) == 1)
    n = x.shape[1]
    responses = [int(np.any(a != a[np.arange(len(x)) ^ (1 << k)])) for k in range(n)]
    return [sum(responses), distance(x, a, False), distance(x, a, True)]


def check(n):
    """For each requested count r, test an example with at least r switches."""
    x = np.array(list(product([-1, 1], repeat=n)))
    records = []
    if n <= 3:
        for indices in combinations(range(len(x)), len(x) // 2):
            a = -np.ones(len(x))
            a[list(indices)] = 1
            records.append(readout(x, a))
    examples = []
    for r in range(1, n + 1):
        if r == 2 and n == 2:
            a = x[:, 0] * x[:, 1]
        elif r == 2:
            a = np.sign(x[:, :3].sum(axis=1))
        else:
            a = np.sign(x[:, :r].sum(axis=1) + (r % 2 == 0) * x[:, 0])
        m, d, e = readout(x, a)
        odd = r if r % 2 else r + 1
        t = 1 if n == r == 2 else (odd - 1) / (odd + 1)
        assert m >= r
        np.testing.assert_allclose([d, e], [t, 2 * t / (1 + t)], atol=1e-8)
        if records:
            best = np.min([row[1:] for row in records if row[0] >= r], axis=0)
            np.testing.assert_allclose([d, e], best, atol=1e-8)
        examples.append(dict(required=r, actual=m, D=d, E=e))
    return dict(n=n, balanced_functions=len(records), examples=examples)


if __name__ == "__main__":
    data = [check(n) for n in range(1, 9)]
    output_file().write_text(json.dumps(data, indent=2) + "\n")
    print(
        sum(len(row["examples"]) for row in data),
        "examples passed,",
        sum(row["balanced_functions"] for row in data),
        "balanced functions checked",
    )
