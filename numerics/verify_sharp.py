"""Stand-alone integer verifier for the optimal sixth response.
Uses only the Python standard library and the local output-path helper.
"""

from _paths import result_path
from pathlib import Path
from itertools import permutations, product, combinations
import json
from fractions import Fraction


def verify(cert):
    assert set(cert) == {"C", "l", "atoms", "c", "z"}
    X = range(6)
    C, lam, atoms, c, z = (cert[k] for k in ("C", "l", "atoms", "c", "z"))

    def integral(a):
        return type(a) == int or (isinstance(a, list) and all(map(integral, a)))

    assert all(map(integral, (C, lam, atoms, c, z)))
    assert len(C) == len(lam) == 6 and all(len(row) == 6 for row in C)
    assert all(C[i][j] == C[j][i] and abs(C[i][j]) == int(i != j) for i in X for j in X)
    assert all(C[0][j] == 1 for j in range(1, 6))
    assert len(c) == len(atoms) > 0 and min(c) >= 0 and min(lam) >= 0 and sum(lam) > 0
    size = len(c)
    gens = [None] * (size * 2)
    # Twice the internal residual matrix.
    delta = [[(lam[i] + lam[j]) * C[i][j] for j in X] for i in X]
    for k, (kind, p, q) in enumerate(atoms):
        assert len(p) == len(q) == 6 and kind in (0, 1)
        assert all(abs(p[i]) + abs(q[i]) == 1 for i in X)
        gens[k] = p
        gens[k + size] = p if kind else q
        for i, j in product(X, repeat=2):
            A = p[i] * q[j] + q[i] * p[j] if kind else p[i] * p[j] - q[i] * q[j]
            delta[i][j] -= 2 * c[k] * A
    errors = [max(map(abs, row)) for row in delta]
    assert len(z) == 32
    for (_, *tail), coeff in zip(product((-1, 1), repeat=6), z):
        d = [-1] + tail
        assert len(coeff) == size * 2
        assert all(abs(t) <= cost for t, cost in zip(coeff, c + c))
        for i in X:
            dot = sum(t * g[i] for t, g in zip(coeff, gens))
            errors[i] = max(errors[i], 2 * (lam[i] - d[i] * dot))
    upper = Fraction(2 * sum(c) + sum(errors), sum(lam))
    assert upper <= Fraction(5, 6)
    return dict(
        atoms=size,
        weights=lam,
        sum_weights=sum(lam),
        cost=sum(c),
        twice_errors=errors,
        upper=str(upper),
    )


def coverage(C):
    # Reorient each permuted representative so edges from site zero are positive.
    # Applying global negation negates all edges amongst sites 1 through 5
    # after normalisation.
    triples = list(combinations(range(1, 6), 2))
    hits = set()
    for perm in permutations(range(6)):
        v = perm[0]
        s = tuple(C[v][perm[i]] * C[v][perm[j]] * C[perm[i]][perm[j]] for i, j in triples)
        hits.add(s)
        hits.add(tuple(-x for x in s))
    return hits


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    certs = json.loads(Path(__file__).with_name("cert.json").read_text())
    seen = set()
    report = {}
    for i, cert in sorted(certs.items()):
        if not cert:
            print("missing", i)
            continue
        row = verify(cert)
        hits = coverage(cert["C"])
        assert seen.isdisjoint(hits)
        seen.update(hits)
        row["sign_patterns"] = len(hits)
        report[i] = row
        print(i, row)
    assert seen == set(product((-1, 1), repeat=10))
    result_path("verify_sharp").write_text(json.dumps(report, indent=2) + "\n")
