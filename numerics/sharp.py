"""Optional LP discovery script for the sixth switch response, using SciPy and NumPy.

Run from any directory. The output is build/results/candidate.json.
The checked proof uses cert.json and verify_sharp.py and needs no solver.
Candidate solutions may depend on the LP solver version. Always check them
with verify_sharp.verify and verify_sharp.coverage before use.
"""

from _paths import result_path
import os

for v in ["VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
from itertools import product, permutations
import numpy as np
from scipy.optimize import linprog
import warnings

warnings.filterwarnings("ignore", message="Unrecognized options detected")


def lp(*a, **kw):
    r = linprog(*a, method="highs-ds", options={"threads": 1}, **kw)
    if not r.success:
        raise RuntimeError(r.message)
    return r


(I, J) = np.triu_indices(6, 1)
(a, b) = np.triu_indices(6, 0)


def classes():
    """Include just one representative per signing, permutation and reversal orbit."""
    A = set()
    P = np.array(list(permutations(range(6))))
    for s in product([-1, 1], repeat=10):
        C = np.ones((6, 6), int) - np.eye(6, dtype=int)
        C[I[5:], J[5:]] = C[J[5:], I[5:]] = s
        if s in A:
            continue
        T = C[P[:, :, None], P[:, None, :]]
        block = T[:, I[5:], J[5:]] * T[:, I[5:], 0] * T[:, J[5:], 0]
        A.update(map(tuple, block))
        A.update(map(tuple, -block))
        yield C


X = np.array(list(product([-1, 1], repeat=6)))
pairs = [(x, y) for x in X[:32] for y in X if tuple(x) <= tuple(y) and tuple(x) <= tuple(-y)]
(x, y) = (np.array(q) for q in zip(*pairs))
B = (x[:, a] * y[:, b] + x[:, b] * y[:, a]) // 2
W = np.array(list(product([-1, 0, 1], repeat=6))[:364])
cuts = [(p, x * (p == 0)) for p in W for x in X if np.all(x[p != 0] == 1)]
(p, q) = (np.array(t) for t in zip(*cuts))
B = np.r_[B, p[:, a] * q[:, b] + p[:, b] * q[:, a]]
P = np.r_[(x + y) // 2, p]
Q = np.r_[(x - y) // 2, p]


def adv(C):
    s = np.eye(6, dtype=int)
    T = (s[:, a] + s[:, b]) * C[a, b]
    O = np.r_[np.ones(len(B)), np.zeros(6)]
    D = np.c_[np.r_[2 * B, -T], 1 - O]
    return (D, O)


import json


def separate(c, l):
    """Find exterior coefficients for each orthant or return violating columns."""
    keep = c > 1e-08
    A = np.r_[P[keep], Q[keep]]
    x = np.r_[c[keep], c[keep]]
    k = len(x)
    Z = np.r_[np.zeros(k), -1]
    rows = []
    cert = []
    mx = 1
    for d in X[:32]:
        U = np.c_[-(A * d).T, np.ones(6)]
        r = lp(Z, A_ub=U, b_ub=-l, bounds=[(-v, v) for v in x] + [(None, None)])
        cert.append(np.clip(r.x[:-1], -x, x))
        mx = min(mx, -r.fun)
        if r.fun > 1e-07:
            v = -r.ineqlin.marginals * d
            rows.append(v / np.min(np.abs(v[np.abs(v) > 1e-07])))
    return (mx, rows, np.array(cert))


def solve(i, C):
    """Add violated exterior inequalities until the target bound is certified or the iteration budget runs out."""
    (D, O) = adv(C)
    w = W.copy()
    for j in range(22):
        Z = np.c_[-(abs(P @ w.T) + abs(Q @ w.T)).T, abs(w)]
        r = lp(O, A_eq=D.T, b_eq=[0] * 21 + [6], A_ub=Z, b_ub=np.zeros(len(Z)))
        (c, l) = (r.x[:-6], r.x[-6:])
        (mx, extra, cert) = separate(c, l)
        print(i, j, r.fun, (c > 1e-08).sum(), mx, len(extra), flush=True)
        if r.fun + 6 * max(-mx, 0) < 2.49999 or (mx > 1e-05 and r.fun < 2.500001):
            keep = c > 1e-08
            atoms = [
                [int(k >= len(x)), P[k].tolist(), (Q[k] if k < len(x) else q[k - len(x)]).tolist()]
                for k in np.flatnonzero(keep)
            ]
            scale = 1000000
            data = dict(
                C=C.tolist(),
                atoms=atoms,
                c=np.rint(c[keep] * scale).astype(int).tolist(),
                l=np.rint(l * scale).astype(int).tolist(),
                z=np.rint(cert * scale).astype(int).tolist(),
            )
            return data
        if len(extra) == 0:
            return None
        w = np.unique(np.r_[w, np.array(extra).round(8)], axis=0)


if __name__ == "__main__":
    data = {}
    for i in [9, 8, 5, 7, 4, 0, 1, 2, 3, 6]:
        data[i] = solve(i, list(classes())[i])
        result_path("candidate").write_text(json.dumps(data, separators=(",", ":")) + "\n")
