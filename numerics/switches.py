"""Fresh finite checks of the preliminary estimates and pure-state bounds.
Run with ordinary Python 3 and NumPy, without -O.
"""

from _paths import result_path
import os

for var in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
from itertools import product, permutations, combinations
from fractions import Fraction as F
from collections import Counter
import json
from math import comb, prod, log2, sqrt
import numpy as np


def signs(n):
    k = np.arange(2**n)[:, None]
    return (1 - 2 * ((k >> np.arange(n)) & 1)).astype(np.int32)


def response_diagonal(v):
    count = len(v)
    index = np.arange(count)
    return [int(np.abs(v - v[index ^ (1 << i)]).max()) for i in range(count.bit_length() - 1)]


def paley(q):
    # Residues in the first q positions, infinity in the last position.
    C = np.zeros((q + 1, q + 1), dtype=np.int32)
    for i, j in product(range(q), repeat=2):
        a = pow(i - j, (q - 1) // 2, q)
        C[i, j] = -1 if a == q - 1 else a
    C[-1, :q] = 1
    C[:q, -1] = -1 if q % 4 == 3 else 1
    assert np.array_equal(C @ C.T, q * np.eye(q + 1))
    return C


def small_switches():
    six = paley(5)
    five = six[:5, :5]
    out = {}
    for c, scale in [(six, 12), (five, 8)]:
        n = len(c)
        x = signs(n)
        k = x @ c @ x.T
        assert np.abs(k).max() == scale
        rates = [F(a, 2 * scale) for a in response_diagonal(k.diagonal())]
        assert rates == [F(5, 6) if n == 6 else F(1)] * n
        out[n] = dict(
            norm=int(np.abs(k).max()),
            profiles=dict(Counter(",".join(map(str, sorted(row))) for row in np.abs(x @ c))),
            subunit_diagonals=int(np.sum(np.abs(k.diagonal()) < scale)),
            responses=list(map(str, rates)),
        )
    assert out[5]["subunit_diagonals"] == 12
    # Geometric LP verification from the vertices of the two-dimensional outer bound.
    vertices = [(0, 0), (F(16, 6), 0), (2, F(4, 5)), (0, 2)]
    best = max((x + y) / 3 for x, y in vertices)
    assert best == F(14, 15)
    out["LP_optimum"] = str(best)
    counts = Counter()
    for I in combinations(range(6), 3):
        for i in I:
            for j in set(range(7)) - set(I):
                counts[i, j] += 1
    assert all(v == (10 if j == 6 else 6) for (i, j), v in counts.items()) and len(counts) == 36
    out["cut_multiplicities"] = sorted(set(counts.values()))
    out["E_r"] = [str(F(int(np.abs(signs(n).sum(1)).sum()), 2**n)) for n in range(1, 8)]

    def mux(a, b, c, d):
        return b * np.where(b == c, a, d)

    u = signs(8)
    a, b, c, d = u[:, 0], u[:, 5], u[:, 6], u[:, 3]
    v = u.copy()
    v[:, 6] *= v[:, 5]
    take = v[:, 6] < 0
    v[take, 0], v[take, 3] = u[take, 3], u[take, 0]
    v[:, 0] *= v[:, 5]
    assert len(set(map(tuple, v))) == 256 and np.array_equal(v[:, 0], mux(a, b, c, d))
    w = signs(10).T
    f4 = mux(*w[:4])
    f10 = mux(f4, w[8], w[9], mux(*w[4:8]))
    assert response_diagonal(f4[:16]) == [2] * 4 and response_diagonal(f10) == [2] * 10
    assert not f4.sum() and not f10.sum()
    out["selector_switches"] = [4, 10]
    # Verify the fractional k=3 example on every triple and equal contexts.
    x = signs(2)
    a = x[:, 0, None, None]
    b = x[:, 1, None, None]
    t = x[None, :, 0, None] * x[None, None, :, 0]
    vals = np.where(t == 1, a, b)
    idx = np.arange(4)
    assert vals.sum() == 0 and np.array_equal(vals[idx, idx, idx], x[:, 0])
    assert abs(vals[0::2, 0::2, 0::2].mean() - vals[1::2, 1::2, 1::2].mean()) == 2
    # Fix x2 at + then - and uniformly randomize x1 on all three copies.
    out["fractional_switch"] = float(abs(vals[:2, :2, :2].mean() - vals[2:, 2:, 2:].mean()) / 2)
    assert out["fractional_switch"] == 0.5
    return out


def tensor_checks():
    # Build the trilinear tensor element by element for q=11. For fixed first
    # argument this is a symmetric bilinear matrix on signs y,z. Maximize z
    # analytically. Negating individual strings and cyclically shifting the
    # eleven finite residues preserve |N|.
    c = paley(11)
    assert np.array_equal(c, -c.T)
    e = np.eye(12, dtype=np.int32)
    z = np.einsum("ij,ik->ijk", c, c)
    tensor = z + z.transpose(1, 0, 2) + z.transpose(1, 2, 0) - 3 * np.einsum("ij,ik->ijk", e, e)
    assert all(np.array_equal(tensor, tensor.transpose(p)) for p in permutations(range(3)))
    x = signs(12)
    d = np.einsum("ijk,ai,aj,ak->a", tensor, x, x, x)
    assert response_diagonal(d) == [720] * 12
    profile = x * (x @ c.T)
    assert np.all(profile.sum(axis=1) == 0) and np.all((profile**2).sum(axis=1) == 132)
    assert np.all((profile + x.prod(axis=1, keepdims=True)) % 4 == 0)
    y = x[:2048]
    reps = {}
    for v in y:
        canonical = min(tuple(np.roll(v[:11], k)) for k in range(11))
        reps.setdefault(canonical, v)
    assert len(reps) == 188
    maxN = 0
    for v in reps.values():
        m = np.tensordot(v, tensor, axes=(0, 0))
        maxN = max(maxN, int(np.abs(y @ m).sum(axis=1).max()))
    assert maxN == 360
    # D_i evaluated directly from both signs, independently of expansion.
    Dmin = lambda a, b, c: a * a + b * b + c * c - 3 - abs(a * b + b * c + c * a - 3)
    minima = [Dmin(-11, b, c) for b, c in product([1, -11], [-1, 11])]
    assert minima == [116, 116, 100, 236]
    # Three-copy, four-site kernel with a 2 by 2 Walsh matrix.
    x = signs(4)
    q = x[:, 2:] @ np.array([[1, 1], [1, -1]])
    raw = np.einsum("ai,bi,ci->abc", x[:, :2], q, q)
    total = sum(raw.transpose(p) for p in permutations(range(3)))
    assert np.abs(total).max() == 24 and all(
        np.array_equal(np.flip(total, axis=j), -total) for j in range(3)
    )
    ix = np.arange(16)
    assert response_diagonal(total[ix, ix, ix])[:2] == [48] * 2
    return dict(
        order12_orbit_reps=len(reps),
        reduced_pairs=len(reps) * len(y),
        triples_covered=2**36,
        max_N=maxN,
        switch_numerators=response_diagonal(d),
        minima=minima,
        profile_count=len(set(tuple(sorted(row)) for row in profile)),
        forrelation_n4_max=int(np.abs(total).max()) / 24,
    )


def rotation_checks():
    # A different orthogonal complement basis, obtained by complex Fourier transform.
    w = (signs(3) < 0).sum(axis=1)
    sym = []
    residual = []
    for j in (0, 2, 1, 3):
        idx = np.flatnonzero(w == j)
        m = len(idx)
        fourier = np.fft.fft(np.eye(m)) / np.sqrt(m)
        u = np.zeros((8, m), complex)
        u[idx] = fourier
        sym.append(u[:, 0])
        if m == 3:
            residual.extend([u[:, 1], u[:, 2]])
    j3 = np.array(sym).T @ np.array(residual[2:] + residual[:2]).conj()
    j3 += j3.conj().T.copy()
    errors = {}
    for k in (3, 4):
        J = np.kron(j3, np.eye(2 ** (k - 3)))
        I = np.eye(2**k)
        P = np.diag(signs(k).prod(axis=1))
        T = P @ J
        assert np.linalg.norm(T @ P + J) < 1.0e-13
        assert np.linalg.norm(P @ T - J) < 1.0e-13
        assert np.linalg.norm(J + J @ P @ P) > 1
        emax = 0
        for b in (-1, -0.73, 0, 0.42, 1):
            # Spectral calculus for iPJ.
            t, V = np.linalg.eigh(1j * T)
            U = (V * np.exp(-1j * t * np.arccos(b) / 2)) @ V.conj().T
            A = U.conj().T @ P @ U
            m = np.zeros_like(A)
            perms = list(permutations(range(k)))
            for pi in perms:
                idx = np.arange(2**k).reshape((2,) * k).transpose(pi).flatten()
                m += A[np.ix_(idx, idx)] / len(perms)
            for E in (
                J - J.conj().T,
                J @ J - I,
                U @ U.conj().T - I,
                m - b * P,
                A - b * P - sqrt(1 - b * b) * J,
            ):
                emax = max(emax, float(np.linalg.norm(E)))
        assert emax < 1.0e-12
        errors[k] = emax
    return errors


def moments(m, s, t):
    # Use replica permutations and the channel-weighted swap directly, avoiding
    # Pauli combinatorics in the Haar average. Rescale M to have integer entries.
    d = 4**m
    z = np.eye(4, dtype=np.int64)
    M = (t.denominator - t.numerator) * z + 2 * t.numerator * z[[0, 2, 1, 3]]

    def power(k):
        n = 2 * k
        G = M if k == 1 else np.kron(M, M)
        total = F()
        indices = np.arange(2**n)
        for perm in permutations(range(n)):
            x = indices.reshape((2,) * n).transpose(perm).flatten()
            a = F(int(G[x, indices].sum()), (2 * t.denominator) ** k)
            b = int((x == indices).sum())
            total += a**s * b ** (2 * m - s)
        return total / prod(d + j for j in range(n))

    mu = power(1)
    return mu - F(1, 2**s), power(2) - mu**2


def noisy_checks():
    out = {}
    for m in (1, 2, 3, 5, 10):
        d = 4**m
        for s in (m, 2 * m):
            for t in (F(0), F(1, 3), F(9, 16), F(1)):
                eta, var = moments(m, s, t)
                S = (1 + 3 * t) ** s - 1
                W = (1 + 3 * t**2) ** s - 1
                H = (1 + 6 * t - 3 * t**2) ** s - 1 - 2 * S
                assert eta == S / (2**s * (d + 1))
                assert var == 2 * (d * (d + 1) * W + (d + 1) * H - S * S) / (
                    4**s * (d + 1) ** 2 * (d + 2) * (d + 3)
                )
                assert var <= (F(2, 3 * s) + F(2, d)) * eta**2
                if m == 2 and t == F(9, 16):
                    out[f"m2_s{s}_pquarter"] = [float(eta), float(var)]
    out["exact_derived_moment_cases"] = 40
    t = (2 * sqrt(2) - 1) / 3
    out["witness_sd_exponents"] = [3 - log2(1 + 3 * t * t) / 2, 4 - log2(1 + 3 * t * t)]
    out["thresholds"] = [1 - sqrt(t), 1 - sqrt((2**1.75 - 1) / 3), 1 - 3 ** (-0.25), 1 - t**0.25]

    def bayes(n, x, y):
        return float(
            sum(comb(n, k) * max(r**k * (1 - r) ** (n - k) for r in (x, y)) for k in range(n + 1))
            / 2
        )

    t = F(19, 20) ** 2
    out["bell_control"] = [
        bayes(20, F(1, 2), (1 + t) / 2),
        bayes(2, (1 + F(1, 1024)) / 2, (1 + ((1 + 3 * t * t) / 4) ** 5) / 2),
    ]
    # Hadamard-conjugate field Hamiltonian in the computational basis.
    x = signs(8)
    ix = np.arange(len(x))
    H = np.zeros((len(x), len(x)))
    for i in range(8):
        H[ix, ix ^ (1 << ((i - 1) % 8)) ^ (1 << ((i + 1) % 8))] = -x[:, i]
    table = {}
    for g in (0, 0.5, 1, 1.5, 2):
        val, vec = np.linalg.eigh(H - np.diag(g * x.sum(axis=1)))
        assert val[1] > val[0] + 1e-8
        c = [
            sum(np.linalg.svd(vec[:, 0].reshape(2**j, -1), compute_uv=False) ** 4)
            for j in (2, 4, 8)
        ]
        table[g] = [float(c[1] - c[0]), float(c[2] - c[1])]
    out["chain_contrasts"] = table
    return out


def pure_checks():
    rng = np.random.default_rng(197605)

    # Construct the noisy density operator by contraction on each one-qubit
    # factor, use direct Frobenius norms to evaluate noisy purities.
    def apply(state, n, p):
        a = np.outer(state, state.conj()).reshape((2,) * (2 * n))
        for i in range(n):
            x = np.moveaxis(a, (i, n + i), (0, 1))
            reduced = x[0, 0] + x[1, 1]
            x *= 1 - p
            x[0, 0] += p * reduced / 2
            x[1, 1] += p * reduced / 2
        return a.reshape(2**n, 2**n)

    checked = 0
    min_ratio = 1e9
    for m in (1, 2, 3):
        d = 4**m
        L = 2**m
        psi = rng.normal(size=(64, d)) + 1j * rng.normal(size=(64, d))
        psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        for x in list(psi) + [
            np.eye(d)[0].astype(complex),
            np.eye(L).flatten().astype(complex) / sqrt(L),
        ]:
            for t in (0.0, 0.1, 1 / 3, 0.5, 0.75, 1.0):
                h = 1 + 3 * t
                state = apply(x, 2 * m, 1 - sqrt(t))
                ce = np.linalg.norm(state) ** 2
                for a, b in [(0, 2), (1, 3)]:
                    ca = np.linalg.norm(np.trace(state.reshape((L,) * 4), axis1=a, axis2=b)) ** 2
                    assert ce + 1e-12 >= (h / 4) ** m * ca
                    if h >= 2:
                        gap = (ce - ca / L) / (h / 4) ** (2 * m)
                        q = 4 * t / h
                        lower = sum(
                            comb(m, j) * q**j * (1 - q) ** (m - j) * max(0, 1 - 2 ** (m - 2 * j))
                            for j in range(m + 1)
                        )
                        assert gap + 1e-12 >= lower >= 1 / 3 - 1e-12
                        min_ratio = min(min_ratio, gap)
                    checked += 1
    return dict(count=checked, min_ratio_for_h_ge_2=float(min_ratio))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    d = {
        fn.__name__: fn()
        for fn in (small_switches, tensor_checks, rotation_checks, noisy_checks, pure_checks)
    }
    result_path("switches").write_text(json.dumps(d, indent=2) + "\n")
    print("All checks passed.")
