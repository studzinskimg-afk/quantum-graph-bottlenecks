"""Check swap moments, Bell decoding and a separate spin-chain example.

Permutation traces give Haar moments by rational arithmetic. The last
example diagonalises the periodic -XZX + g YY Hamiltonian at four field
values. Its interaction differs from the transverse field in the paper.
"""

from _output import output_file
from fractions import Fraction as F
from itertools import permutations, product
from math import prod, sqrt
import json
import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"


def trace(pi, mask):
    """Trace of the permutation composed with selected disjoint transpositions."""
    image = list(pi)
    for i, on in enumerate(mask):
        if on:
            image[2 * i], image[2 * i + 1] = image[2 * i + 1], image[2 * i]
    return sum(
        all(bits[j] == bits[k] for j, k in enumerate(image))
        for bits in product(range(2), repeat=len(pi))
    )


def haar_trace(m, s, a, b, k):
    """Return moment k of the mean of s factors a I + b SWAP on a Haar input."""
    d = 4**m
    out = F(0)
    for pi in permutations(range(2 * k)):
        local = sum(
            a ** (k - sum(mask)) * b ** sum(mask) * trace(pi, mask)
            for mask in product((0, 1), repeat=k)
        )
        out += local**s * trace(pi, ()) ** (2 * m - s)
    return out / prod(range(d, d + 2 * k))


def moments(m, s, p):
    d = 4**m
    t = (1 - p) ** 2
    a = (1 - t) / 2
    raw = [haar_trace(m, s, a, t, k) for k in (1, 2)]
    S = (1 + 3 * t) ** s - 1
    W = (1 + 3 * t * t) ** s - 1
    H = (1 + 6 * t - 3 * t * t) ** s - 1 - 2 * S
    mu = (d + 1 + S) / (2**s * (d + 1))
    rv = 2 * (d * (d + 1) * W + (d + 1) * H - S * S) / ((d + 2) * (d + 3) * (d + 1 + S) ** 2)
    assert mu == raw[0] and rv == raw[1] / mu**2 - 1 and 0 <= rv <= F(2, d)
    shift = mu - F(1, 2**s)
    if S:
        assert (raw[1] - mu**2) / shift**2 <= 2 / S + F(2, d)
    if s == 2 * m:
        # Measure a + t SWAP after one layer, then pull the first layer back.
        v = ((1 + 3 * t * t) / 4) ** s
        assert haar_trace(m, s, a + a * t, t * t, 1) == (1 + d * v) / (d + 1)
        # Second moment of a single weighted shot, averaged over the prior.
        y2 = haar_trace(m, s, a * a + t * t + 2 * a * a * t, 2 * a * t * t, 1)
        assert y2 <= 2 * v
    return {"m": m, "s": s, "p": str(p), "mean": float(mu), "rel_var": float(rv)}


def parity_law(states):
    # A computational-basis pair gives + for identical bits at a node,
    # and a fair swap sign for distinct bits.
    law = {r: F(0) for r in product((-1, 1), repeat=3)}
    for x, y in product(states, repeat=2):
        for r in law:
            law[r] += (
                prod(F(1, 2) if i != j else F(a == 1) for i, j, a in zip(x, y, r))
                / len(states) ** 2
            )
    assert sum(law.values()) == 1
    return law


raw = list(product((0, 1), repeat=3))
p0 = parity_law(raw)
p1 = parity_law([x for x in raw if sum(x) % 2 == 0])
tv = sum(abs(p1[x] - p0[x]) for x in p0) / 2
assert tv == F(1, 16)


def rank_distribution(h, t):
    dist = [F(1)] + [F(0)] * h
    for _ in range(t):
        new = [F(0)] * (h + 1)
        for r, prob in enumerate(dist):
            p_stay = F(1, 2 ** (h - r))
            new[r] += prob * p_stay
            if r < h:
                new[r + 1] += prob * (1 - p_stay)
        dist = new
    assert sum(dist) == 1
    return dist


def exact_errors(n, K):
    N = 2 * n
    X = rank_distribution(N, K - 1)
    Y = rank_distribution(N - 1, K - 1)
    f0, f1 = 1 - X[-1], 1 - Y[-1]
    null_error = f0 - X[-2] / 2
    assert null_error == f0 - F(2**N - 1, 2**K) * (1 - f1)
    return [f0, f1, null_error]


# Bell signs of XX, ZZ and YY satisfy YY = -XX ZZ.
def one_qubit_errors():
    rows = [(x, z, -x * z) for x, z in product((-1, 1), repeat=2)]

    def decode(records):
        candidates = [j for j in range(3) if len({r[j] for r in records}) == 1]
        if len(candidates) == 1:
            j = candidates[0]
            return j if records[0][j] == 1 else None
        return "fail" if candidates else None

    errs = []
    for target in [None, 0, 1, 2]:
        selected = [r for r in rows if target is None or r[target] == 1]
        errs.append(
            F(sum(decode(s) != target for s in product(selected, repeat=4)), len(selected) ** 4)
        )
    assert errs == [F(23, 128)] + [F(1, 8)] * 3
    assert errs == [exact_errors(1, 4)[2]] + [exact_errors(1, 4)[1]] * 3
    return list(map(str, errs))


def cluster():
    import numpy as np

    # Act on each computational bit string with Pauli products directly.
    XZX = np.zeros((256, 256))
    YY = np.zeros_like(XZX)
    for j in range(256):
        z = [1 - 2 * ((j >> i) & 1) for i in range(8)]
        for i in range(8):
            right = (i + 1) % 8
            left = (i - 1) % 8
            XZX[j ^ (1 << left) ^ (1 << right), j] += z[i]
            YY[j ^ (1 << i) ^ (1 << right), j] -= z[i] * z[right]
    out = []
    for g in (0, 0.5, 1, 2):
        e, x = np.linalg.eigh(-XZX + g * YY)
        assert e[1] - e[0] > 1.0e-7

        def purity(s):
            mat = x[:, 0].reshape(-1, 2**s)
            return float(np.sum((mat @ mat.T) ** 2))

        diffs = [purity(2 * s) - purity(s) for s in (1, 2, 4)]
        out.append([g, float(e[0]), *diffs])
    expected = [
        [0, -8, -0.25, 0, 0.75],
        [0.5, -8.509082, -0.233004, -0.001215, 0.730725],
        [1, -10.251662, -0.138181, -0.026493, 0.653373],
        [2, -17.018164, -0.028817, -0.025604, 0.554305],
    ]
    assert np.max(np.abs(np.asarray(out) - expected)) < 5.01e-7
    return out


cases = [
    moments(m, s, F(p, 100))
    for m in (1, 2, 3, 4, 5, 9, 16)
    for s in (m, 2 * m)
    for p in (0, 11, 17, 22, 50, 100)
]
out = {
    "moments": cases,
    "three_node_tv": str(tv),
    "one_qubit_decoder": one_qubit_errors(),
    "n2_K10_rank0_rank1_error0": list(map(float, exact_errors(2, 10))),
    "thresholds": {
        "haar_sign": 1 - sqrt((2 * sqrt(2) - 1) / 3),
        "haar_cost": 1 - sqrt((2**1.75 - 1) / 3),
        "bell_sign": 1 - 3 ** (-0.25),
        "weighted_cost": 1 - ((2 * sqrt(2) - 1) / 3) ** 0.25,
    },
    "cluster": cluster(),
}
output_file().write_text(json.dumps(out, indent=2) + "\n")
print(len(cases), "moments checked")
print(json.dumps({k: v for k, v in out.items() if k != "moments"}, indent=2))
