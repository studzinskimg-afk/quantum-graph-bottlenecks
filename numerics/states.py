"""Exact bounds and small-state checks using NumPy and rational arithmetic."""

from _paths import result_path
import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import comb, sqrt
import json
import numpy as np


def six():
    triples = list(combinations(range(6), 3))
    multiplicities = {
        sum(i in t and j not in t for t in triples)
        for i, j in product(range(6), repeat=2)
        if i != j
    }
    outside = {sum(i in t for t in triples) for i in range(6)}
    assert multiplicities == {6} and outside == {10}
    kappa = {
        r: F(sum(abs(sum(u)) for u in product((-1, 1), repeat=r)), r * 2**r) for r in (3, 5, 6, 7)
    }
    # 2(6X+5Y) + (3X+5Y) and sum_i R_i = 2(X+Y).
    assert (kappa[3], kappa[5], kappa[6]) == (F(1, 2), F(3, 8), F(5, 16))
    upper = F(2 * (2 * 16 + 10), 15 * 6)
    assert upper == F(14, 15)
    return dict(
        triples=len(triples),
        internal=6,
        external=10,
        upper=str(upper),
        kappa={r: str(x) for r, x in kappa.items()},
    )


def conference():
    entries = (-11, -7, -3, 1, 5, 9)

    def slack(x, y, z, sign):
        return x * x + y * y + z * z - 3 - sign * (x * y + y * z + z * x - 3)

    bad = []
    for x, y, z0, sign in product(entries, entries, entries, (1, -1)):
        assert slack(x, y, z0, sign) >= 0
        z = -z0
        s = slack(x, y, z, sign)
        assert s % 8 == 4 and s >= -4
        if s < 0:
            bad.append([x, y, z, sign])
    assert bad == [[1, 1, -1, -1]]
    # Integer profiles with at least seven ones in 1+4u.
    patterns = [
        v
        for k in range(1, 6)
        for v in combinations_with_replacement((-3, -2, -1, 1, 2, 3), k)
        if sum(v) == -3 and sum(x * x for x in v) == 9
    ]
    assert patterns == [(-3,), (-2, -2, 1)]
    minima = [min(slack(-11, y, z, s) for s in (1, -1)) for y, z in product((1, -11), (-1, 11))]
    assert min(minima) > 44
    # Build the character matrix with infinity last, independently of the paper ordering.
    C = np.zeros((12, 12), dtype=int)
    C[11, :11] = 1
    C[:11, 11] = -1
    for i, j in combinations(range(11), 2):
        C[i, j] = 1 if pow(i - j, 5, 11) == 1 else -1
        C[j, i] = -C[i, j]
    assert np.array_equal(C @ C.T, 11 * np.eye(12))
    assert {
        np.abs(C[i] + s * C[j]).sum() for i, j in combinations(range(12), 2) for s in (-1, 1)
    } == {12}
    signs = np.array(list(product((-1, 1), repeat=12)))
    profile = (signs @ C.T) * signs
    assert np.all(profile % 4 == (-signs.prod(axis=1, keepdims=True)) % 4)
    num = 3 * (signs * (profile**2 - 1)).sum(axis=1)
    assert np.max(np.abs(num)) == 360
    switches = [int(np.abs(np.diff(num.reshape(-1, 2, 2**j), axis=1)).max()) for j in range(12)]
    assert switches == [720] * 12
    return dict(
        negative=bad,
        patterns=patterns,
        exceptional_minima=minima,
        diagonal_max=int(np.abs(num).max()),
        diagonal_switch_numerators=switches,
    )


def swap_and_noise():
    checked = 0
    for m in (1, 2, 5, 10, 25, 50):
        L = 2**m
        d = L * L
        for p in (F(0), F(1, 20), F(1, 5), F(1, 2), F(99, 100)):
            t = (1 - p) ** 2
            h = 1 + 3 * t
            eta = {}
            for s in (m, 2 * m):
                S = h**s - 1
                W = (1 + 3 * t * t) ** s - 1
                H = (1 + 6 * t - 3 * t * t) ** s - 1 - 2 * S
                a = 2 * (d * (d + 1) * W + (d + 1) * H - S * S) / ((d + 2) * (d + 3))
                assert 0 <= a / S**2 <= 2 * W / S**2 + F(2, d) <= F(2, 3 * s) + F(2, d)
                assert a / (d + 1 + S) ** 2 <= F(2, d)
                eta[s] = S / (2**s * (d + 1))
                checked += 1
            assert eta[2 * m] / eta[m] == (h**m + 1) / L
            # Mean sign law over unconditioned Haar. Divergence at the average
            # is a check of the four-point inequality only, not a K-pair test.
            div = 0
            for a, b in product((-1, 1), repeat=2):
                q = (1 + F(a, L)) * (1 + F(b, L)) / 4
                diff = ((a + b) * eta[m] + a * b * eta[2 * m]) / 4
                assert q + diff >= 0
                div += diff**2 / q
            assert div <= (2 * eta[m] ** 2 + eta[2 * m] ** 2) / (1 - F(1, L)) ** 2
    return dict(
        exact_parameter_cases=checked,
        witness=1 - sqrt((2 * sqrt(2) - 1) / 3),
        cost_comparison=1 - sqrt((2**1.75 - 1) / 3),
        known_bell=1 - 3 ** (-0.25),
    )


def known_bell():
    def success(n, q, r):
        def mass(p, j):
            return comb(n, j) * p**j * (1 - p) ** (n - j)

        return sum(max(mass(q, j), mass(r, j)) for j in range(n + 1)) / 2

    m, copies, p = 5, 4, F(1, 20)
    local = success(copies * m, F(1, 2), (1 + (1 - p) ** 2) / 2)
    edge = success(copies // 2, (1 + F(1, 4**m)) / 2, (1 + ((1 + 3 * (1 - p) ** 4) / 4) ** m) / 2)
    assert round(float(local), 5) == 0.99589 and round(float(edge), 5) == 0.64591
    return dict(
        m=m,
        copies=copies,
        p=str(p),
        local=str(local),
        swap=str(edge),
        local_decimal=float(local),
        swap_decimal=float(edge),
    )


def purity(state, n, sites):
    others = [j for j in range(n) if j not in sites]
    M = state.reshape((2,) * n).transpose(sites + others).reshape(2 ** len(sites), -1)
    R = M @ M.conj().T
    return float(np.vdot(R, R).real)


def graph():
    bits = np.array(list(product((0, 1), repeat=12)))
    edges = [(1, 4), (3, 6), (5, 8), (7, 10)]
    edges += [(j, j + 1) for j in range(12) if j % 3 != 2]
    phase = sum(bits[:, i] * bits[:, j] for i, j in edges)
    v = (-1.0) ** phase / 64
    blocks = [list(range(3 * i, 3 * i + 3)) for i in range(4)]
    nodes = [purity(v, 12, a) for a in blocks]
    pair = [purity(v, 12, a + b) for a, b in zip(blocks, blocks[1:])]
    assert nodes == [0.5, 0.125, 0.125, 0.5] and pair == [0.25] * 3
    return dict(node=nodes, edge=pair, links=edges)


def field():
    # Build in the computational basis with site 0 the most significant bit.
    n = 8
    bit = np.array(list(product((0, 1), repeat=n)))
    col = np.arange(2**n)
    data = []
    for g in (0.0, 0.5, 1.0, 1.5, 2.0):
        H = np.zeros((2**n, 2**n))
        for j in range(n):
            coupling = 1 - 2 * (bit[:, j - 1] ^ bit[:, (j + 1) % n])
            H[col ^ (1 << (n - 1 - j)), col] = -g - coupling
        assert np.array_equal(H, H.T)
        val, vec = np.linalg.eigh(H)
        v = vec[:, 0]
        assert val[1] - val[0] > 1e-8 and np.linalg.norm(H @ v - val[0] * v) < 1e-10
        row = dict(g=g, energy=float(val[0]), gap=float(val[1] - val[0]))
        for m in (2, 4):
            row[f"m{m}"] = purity(v, n, list(range(2 * m))) - purity(v, n, list(range(m)))
        data.append(row)
    for m, target in [
        (2, [0, -0.02658, -0.04726, -0.02499, -0.01059]),
        (4, [0.75, 0.73248, 0.53834, 0.28423, 0.15413]),
    ]:
        assert [round(r[f"m{m}"], 5) for r in data] == target
    return data


def pauli():
    def failure(h, t):
        p = F(1)
        for j in range(h):
            p *= 1 - F(1, 2 ** (t - j))
        return 1 - p

    N, t = 2, 3
    alt = failure(N - 1, t)
    null = failure(N, t) - F(2**N - 1, 2 ** (t + 1)) * (1 - alt)
    assert (null, alt) == (F(23, 128), F(1, 8))
    return dict(n_A=1, pairs=4, null_error=str(null), alternative_error=str(alt))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    results = {
        f.__name__: f() for f in (six, conference, swap_and_noise, known_bell, graph, field, pauli)
    }
    result_path("states").write_text(json.dumps(results, indent=2) + "\n")
    print("All checks passed.")
