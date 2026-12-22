"""Independent replay of the finite certificate. NumPy object arrays use Python integers.
Enumerate all 32768 labelled patterns under the full action. For each exterior
orthant, bound the whole signed entrywise error by row, including the diagonal.
"""

from _paths import result_path
from pathlib import Path
from itertools import product, permutations
from fractions import Fraction
import numpy as np
import json

root = Path(__file__).parent
records = json.loads((root / "cert.json").read_text())
assert __debug__ and len(records) == 10
S = np.array(list(product([-1, 1], repeat=6)))
ij = np.triu_indices(6, 1)
powers = 2 ** np.arange(15)
hits = np.zeros(32768, int)
summary = {}
for key in sorted(records):
    r = records[key]
    C, l, c, z = [np.array(r[f], dtype=object) for f in ("C", "l", "c", "z")]
    k = len(c)
    assert l.shape == (6,) and not (l < 0).any() and sum(l) > 0
    assert C.shape == (6, 6) and (C == C.T).all() and (abs(C) + np.eye(6, dtype=int) == 1).all()
    assert z.shape == (32, 2 * k) and np.all(abs(z) <= np.tile(c, 2))
    assert all(type(u) is int for a in (C, l, c, z) for u in a.flat)
    # Construct the signed internal coefficients from the actual bilinear inputs.
    err = C * (l[:, None] + l)
    cols = np.zeros((64, 6), dtype=object)
    z = np.vstack((z, -z[::-1]))
    assert len(r["atoms"]) == k
    for j, (kind, u, v) in enumerate(r["atoms"]):
        assert type(kind) is int and kind in [0, 1] and all(type(a) is int for a in u + v)
        x, y = np.array(u, dtype=object) + v, np.array(u, dtype=object) - v
        assert np.all(abs(x) == 1) and np.all(abs(y) == 1)
        if kind == 0:
            err -= c[j] * (np.outer(x, y) + np.outer(y, x))
            cols += np.outer(z[:, j], x + y) + np.outer(z[:, j + k], x - y)
        else:
            err -= c[j] * (np.outer(x, x) - np.outer(y, y))
            cols += np.outer(z[:, j] + z[:, j + k], x + y)
    error = np.maximum(abs(err).max(axis=1), (2 * l - S * cols).max(axis=0))
    ratio = Fraction(2 * sum(c) + sum(error), sum(l))
    assert ratio <= Fraction(5, 6)
    # Exhaustive orbit on all 15 independent edge signs.
    orbit = set()
    for perm in permutations(range(6)):
        T = C.astype(int)[np.ix_(perm, perm)]
        codes = ((S[:, ij[0]] * S[:, ij[1]] * T[ij] + 1) // 2) @ powers
        orbit.update(codes.tolist())
        orbit.update((32767 - codes).tolist())
    hits[list(orbit)] += 1
    summary[key] = dict(
        signs="".join("+" if s > 0 else "-" for s in C[ij][5:]),
        labelled_patterns=len(orbit),
        atoms=k,
        numerator=2 * sum(c) + sum(error),
        denominator=sum(l),
        upper=str(ratio),
    )
assert np.all(hits == 1)
result_path("six").write_text(json.dumps(summary, indent=2) + "\n")
print("Verified all", len(hits), "sign patterns.")
