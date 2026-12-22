"""Finite examples distinguishing the assumptions in the manuscript."""

from _paths import result_path
import os

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[name] = "1"
from fractions import Fraction as F
from math import ceil
import numpy as np
import json

if not __debug__:
    raise RuntimeError("Enable assertions")
out = {}
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
k = np.kron


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-14)


def adj(a):
    return a.conj().T


def gate(t):
    return np.cos(t / 2) * np.eye(4) + 1j * np.sin(t / 2) * k(Z, Y)


def pure(x):
    return np.outer(x, x.conj())


plus = np.ones(4) / 2
bell = gate(np.pi / 2) @ plus
check(bell, np.array([1, 0, 0, 1]) / np.sqrt(2))
for axis in [0, 1]:

    def ptr(psi):
        return pure(psi).reshape(2, 2, 2, 2).trace(axis1=axis, axis2=axis + 2)

    check(ptr(plus), np.ones((2, 2)) / 2)
    check(ptr(bell), I / 2)
theta = np.pi / 6
G = gate(theta)
A = adj(G) @ k(I, Z) @ G
check(A, np.cos(theta) * k(I, Z) + np.sin(theta) * k(Z, X))
check(adj(G) @ k(X, I) @ G, np.cos(theta) * k(X, I) + np.sin(theta) * k(Y, Y))


def response(M, i):
    block = M.reshape(2, 2, 2, 2)
    if i:
        block = block.transpose(1, 0, 3, 2)
    return max(abs(np.linalg.eigvalsh(block[0, :, 0, :] - block[1, :, 1, :]))) / 2


def gap(M, r, s):
    for score in [k(I, Z), k(Z, I)]:
        check(np.trace((r - s) @ score), 0)
    return abs(np.trace((r - s) @ M)) / 2


def distance(M, affine):
    return max(abs(np.linalg.eigvalsh(M - affine)))


r, s = [(np.eye(4) + a * k(Z, X)) / 4 for a in [1, -1]]
check(
    [gap(A, r, s), distance(A, np.cos(theta) * k(I, Z)), response(A, 0), response(A, 1)],
    [0.5, 0.5, 0.5, np.sqrt(3) / 2],
)
out["gate"] = {
    "input_purity": 1,
    "output_purity": "1/2",
    "both_Z_probabilities": "1/2",
    "pi_over_6_min_response_and_D": "1/2",
    "reverse_X_identity": True,
}
# Append an idle third qubit to this two-qubit effect. Each pair of
# matching lower and upper bounds below determines D exactly.
B = (k(Z, I) + k(I, Z)) / 4 + k(Z, Z) / 2
r, s = [(np.eye(4) + a * k(Z, Z)) / 4 for a in [1, -1]]
check(np.diag(B), [1, -0.5, -0.5, 0])
check(
    [gap(B, r, s), distance(B, (k(Z, I) + k(I, Z)) / 4), response(B, 0), response(B, 1)],
    [0.5, 0.5, 0.75, 0.75],
)
C = k((Z + X) / np.sqrt(2), I)
r, s = [(np.eye(4) + a * k(X, I)) / 4 for a in [1, -1]]
check(
    [
        gap(C, r, s),
        distance(C, k(Z, I) / np.sqrt(2)),
        response(C, 0),
        response(np.diag(np.diag(C)), 0),
    ],
    np.ones(4) / np.sqrt(2),
)
out["nonprojective_not_majority"] = {
    "D": "1/2",
    "two_responses": "3/4",
    "spectrum": np.diag(B).tolist(),
}
out["dephasing"] = {"D": "1/sqrt(2)", "loss": 0}
assert 6 * F(14, 15) - 5 == F(3, 5) < F(5, 6)
out["sixth_given_five_perfect_upper_bound"] = "3/5"
# A constant-probability effect on identical copies, without copy symmetry.
P = k(Z, I)
J = np.eye(4)
E = np.eye(16) / 2 + (k(P, J) - k(J, P)) / 4
swap = np.eye(16).reshape(4, 4, 4, 4).transpose(1, 0, 2, 3).reshape(16, 16)
assert np.all((np.diag(E) >= 0) & (np.diag(E) <= 1))
check(np.linalg.norm(E @ swap - swap @ E, ord=2), 1)
for w in [J / 4, pure(bell), pure(plus), np.diag([0.1, 0.4, 0.3, 0.2])]:
    check(np.trace(E @ k(w, w)), 0.5)
out["effect"] = {"commutator_norm": 1, "identical_copies_probability": "1/2"}
# Evaluate Bell basis probabilities and the Fourier formula on one qubit.
paulis = [I, X, Z, Y]
labels = [(0, 0), (1, 0), (0, 1), (1, 1)]
bvec = [k(I, p) @ bell for p in paulis]
for w in [I / 2, (I + Y) / 2, (I - X) / 2, (I + (X + Y + Z) / 2) / 2]:
    c = np.array([np.trace(w @ p) for p in paulis])
    reconstruction = sum(p * a for p, a in zip(paulis, c)) / 2
    check(reconstruction, w)
    check(np.trace(reconstruction - I / 2), 0)
    mass = np.array([v.conj() @ k(w, w) @ v for v in bvec])
    formula = np.array(
        [
            sum((-1) ** (x * v + z * u + x * z) * a * a for (x, z), a in zip(labels, c)) / 4
            for u, v in labels
        ]
    )
    check(mass, formula)
    check(sum(formula), 1)
    check(sum(formula - c[0] ** 2 / 4), 0)
assert ((1 - F(2, 2**3)) + F(2, 3)) / 2 == F(17, 24) > F(2, 3)
out["pauli"] = {
    "trace_and_Bell_mass_with_identity": 1,
    "without_identity": 0,
    "decoder_to_test_fresh_copies": 3,
    "balanced_success_lower": "17/24",
}
# A rank-four maximally entangled plant on the hub and j, m=5, p=0.
b = F(1, 32)
cj = F(1, 4)
cjk = cj * b
assert cjk != b * b and cjk - b * cj - b * b + b * b == 0
out["spectator"] = {"edge_jk": str(cjk), "null": str(b * b), "centred": 0}


def excess(m, h):
    L = 2**m
    d = L**2
    return (h**m - 1) / (L * (d + 1)), (h ** (2 * m) - 1) / (d * (d + 1))


out["growing_blocks"] = {}
for s in (5, 8, 12, 16):
    a, e = excess(s, F(2))
    R = (e / a) ** 2
    assert R == (1 + F(1, 2**s)) ** 2 and 1 < R < 100 * s
    lam = 1 / a**2 + s / e**2
    assert lam == (R + s) / e**2
    out["growing_blocks"][s] = {"lambda_over_s_16_to_s": float(lam / (s * 16**s))}
m = 5
L = 2**m
h = 1 + 3 * F(1, 5000) ** 2
a, e = excess(m, h)
kcap = ceil(24 * (L + 1) ** 2 * (1 - F(1, L)) / a)
K = 11 * kcap
assert K == 15225305345926280 and K * (e * e + a * a) < F(14, 10**6)
out["known_edge"] = {
    "k": kcap,
    "pairs": K,
    "scaled": float(K * (e**2 + a**2)),
    "record_lower": 1.4e-5,
}
# Worst allowed block size for the universal graph lower constants.
d = L**2
sigma2 = 1 - F(1, d)
good = 1 - F(8 * L, d + 1)
V = 1 + F(2, 3 * m) + F(2, d)
det = good * sigma2**2 / (648 * (F(301, 100) ** 4 - 1))
loc = 512 * sigma2 * good / (576 * 544 * 1025 * V)
assert det > F(14, 10**6) and loc > F(1, 10**6)
out["smallest_block_coefficients"] = {"detection": float(det), "location": float(loc)}
# A known product of Bell pairs at fixed noise. These two count tests
# answer a different question from the conditioned Haar experiment.
from math import comb, sqrt


def opt(n, p, q):
    def prob(j, x):
        return comb(n, j) * x**j * (1 - x) ** (n - j)

    return sum(max(prob(j, p), prob(j, q)) for j in range(n + 1)) / 2


t = F(19, 20) ** 2
loc = opt(20, F(1, 2), (1 + t) / 2)
whole = opt(2, (1 + F(1, d)) / 2, (1 + ((1 + 3 * t * t) / 4) ** m) / 2)
assert (round(float(loc), 5), round(float(whole), 5)) == (0.99589, 0.64591)
out["known_Bell_pairs"] = {"local": float(loc), "edge": float(whole)}
crossings = [
    1 - sqrt((2 ** (7 / 4) - 1) / 3),
    1 - ((2 * sqrt(2) - 1) / 3) ** 0.25,
    1 - sqrt((2 * sqrt(2) - 1) / 3),
    1 - 1 / sqrt(3),
]
assert [round(x, 5) for x in crossings] == [0.11238, 0.11643, 0.21931, 0.42265]
out["thresholds"] = dict(
    zip(["single_copy_bound", "individual_signs", "witness", "limiting_dominance"], crossings)
)
# Nonpositive contrast cannot exclude entanglement. White noise plus half a singlet.
vec = np.array([0, 1, -1, 0]) / np.sqrt(2)
rho = np.eye(4) / 8 + np.outer(vec, vec) / 2
marg = np.trace(rho.reshape(2, 2, 2, 2), axis1=0, axis2=2)
pt = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
assert np.isclose(np.trace(rho @ rho) - np.trace(marg @ marg), -1 / 16)
assert np.isclose(np.linalg.eigvalsh(pt)[0], -1 / 8)
out["singlet"] = {"contrast": "-1/16", "minimum_partial_transpose_eigenvalue": "-1/8"}
result_path("examples").write_text(json.dumps(out, indent=2) + "\n")
print("All witness checks passed.")
