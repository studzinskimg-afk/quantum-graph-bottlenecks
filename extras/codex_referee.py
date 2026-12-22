"""Run finite examples of the readout, graph and Pauli experiments.

The script generates its own inputs and uses NumPy. Some tests count
all possibilities for a fixed size. The random checks compare formulas
with a sample of states. Timings depend on the machine.
"""

from _output import output_file
import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"
import time

start = time.perf_counter()
import itertools as it
import json
import math
from fractions import Fraction as F
import numpy as np

SEED = 7320941
rng = np.random.default_rng(SEED)
I = np.eye(2)
Z = np.diag([1.0, -1.0])
X = I[::-1]
Y = 1j * X @ Z
tol = 3e-10


def strings(n):
    return np.array(list(it.product((1, -1), repeat=n)), dtype=int)


def tensor(*xs):
    out = 1
    for x in xs:
        out = np.kron(out, x)
    return out


def pure(v):
    return np.outer(v, v.conj())


def gaussian(shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def state(d, rank=1):
    g = gaussian((d, rank))
    return (g @ g.conj().T) / np.vdot(g, g).real


def purity(rho):
    return float(np.vdot(rho, rho).real)


def marginal(rho, dims, keep):
    rest = [i for i in range(len(dims)) if i not in keep]
    order = list(keep) + rest
    size = math.prod(dims[i] for i in keep)
    t = rho.reshape(tuple(dims) * 2).transpose(order + [i + len(dims) for i in order])
    return np.trace(t.reshape(size, -1, size, len(rho) // size), axis1=1, axis2=3)


def twirl(a, d, k):
    indices = np.arange(d**k).reshape((d,) * k)
    out = np.zeros_like(a, dtype=np.result_type(a, float))
    for perm in it.permutations(range(k)):
        j = indices.transpose(perm).ravel()
        out += a[np.ix_(j, j)]
    return out / math.factorial(k)


def expectation(a, rho, k):
    return np.einsum("ij,ji->", a, tensor(*([rho] * k))).real


def check_polarization():
    # Subtract the copy average to obtain terms invisible on identical copies.
    vals = {}
    z = strings(2)
    for k in (1, 2, 3):
        basis = np.column_stack((np.ones(4), z))
        columns = []
        for mon in it.combinations_with_replacement(range(3), k):
            v = tensor(*(basis[:, j] for j in mon))
            columns.append(np.diag(twirl(np.diag(v), 4, k)))
        mat = np.array(columns).T
        assert np.linalg.matrix_rank(mat) == math.comb(k + 2, k)
        b = mat @ rng.normal(size=len(columns))
        b /= 2 * np.max(abs(b))
        g = gaussian((4**k, 4**k))
        g = g + g.conj().T
        a = np.diag(b) + (g - twirl(g, 4, k)) / (3 * np.linalg.norm(g))
        norm = np.max(abs(np.linalg.eigvalsh(a)))
        assert np.max(abs(b)) <= norm + tol and norm <= 1 + tol
        err = np.linalg.norm(twirl(a, 4, k) - np.diag(b))
        for rho in [
            np.eye(4)[[0]].T @ np.eye(4)[[0]],
            pure(np.eye(4)[3]),
            pure(np.array([1, 0, 0, 1j]) / np.sqrt(2)),
        ] + [state(4, r) for r in (1, 2, 4) for _ in range(10)]:
            means = rho.diagonal().real @ z
            prod = np.diag(np.prod((1 + z * means) / 2, axis=1))
            err = max(err, abs(expectation(a, rho, k) - expectation(a, prod, k)))
        assert err < tol
        vals[k] = dict(
            rank=len(columns),
            norm_A=norm,
            error=err,
            invisible_Frobenius=np.linalg.norm(a - np.diag(b)),
        )
    cheb = {}
    for k in range(2, 15):
        coeff = [2 * F((k - 2 * r) ** 2 - k, k * (k - 1)) - 1 for r in range(k + 1)]
        for p in (F(0), F(1, 5), F(1, 2), F(1)):
            assert (
                sum(math.comb(k, r) * p**r * (1 - p) ** (k - r) * coeff[r] for r in range(k + 1))
                == 2 * (1 - 2 * p) ** 2 - 1
            )
        cheb[k] = str(max(map(abs, coeff)))
    one = []
    for n in range(2, 7):
        d = 2 ** (n - 1)
        proj = np.ones((d, d)) / d
        other = (np.eye(d) - proj) / (d - 1)
        a = tensor(Z, proj)
        defect = np.linalg.norm(a - 0.5 * tensor(Z, np.eye(d)), ord=2)
        assert np.allclose(proj.diagonal(), other.diagonal())
        assert abs(np.trace(proj @ (proj - other)) / 2 - defect) < tol
        one.append([n, defect, (1 - np.max(proj.diagonal())) / defect])
    a = tensor(Z, X, I, X)
    xp = (I + X) / 2
    assert np.all(a.diagonal() == 0)
    q = lambda bit, t: (1 - expectation(a, tensor((I + bit * Z) / 2, t), 2)) / 2
    witness = dict(D_lower=abs(q(1, xp) - q(1, I / 2)), R=abs(q(1, xp) - q(-1, xp)), Rdeph=0)
    assert np.allclose(list(witness.values()), [0.5, 1, 0])
    return dict(polarization=vals, chebyshev_norm=cheb, k1_n_D_drop_over_D=one, k2_sharp=witness)


def resp(f):
    a = np.array(f).reshape((2,) * (len(f).bit_length() - 1))
    return [float(np.max(abs(np.diff(a, axis=j))) / 2) for j in range(a.ndim)]


def hadamard(m):
    h = np.ones((1, 1), dtype=int)
    while len(h) < m:
        h = np.block([[h, h], [h, -h]])
    return h


def f4(x):
    a, b, c, d = x.T
    return (a * (b + c) + d * (b - c)) // 2


def architecture():
    x = strings(3)
    s = x.sum(axis=1)
    maj = np.sign(s)
    parity = x.prod(axis=1)
    mux = np.where(x[:, 0] == 1, x[:, 1], x[:, 2])
    dual = -parity / 8
    assert np.max(abs(dual @ np.column_stack((np.ones(8), x, parity[:, None] * x)))) == 0
    assert dual @ maj == 0.5
    errors = [np.max(abs(maj - s / a)) for a in (2, 3)]
    assert np.allclose(errors, [0.5, 2 / 3])
    assert np.array_equal(x[s == 1].sum(0), [1] * 3)
    assert np.array_equal(x[parity == 1].mean(0), [0] * 3)
    h = x[:, 1] != x[:, 2]
    assert np.max(abs(mux[h] @ np.column_stack((np.ones(4), x[h])))) == 0
    maj3 = np.sign(x[:, 0, None, None] + x[None, :, 1, None] + x[None, None, :, 2])
    assert np.all(maj3[range(8), range(8), range(8)] == maj)
    u = strings(6)
    fred = np.where(u[:, 0] == -1, u[:, 5], u[:, 4]).reshape(8, 8)
    assert np.array_equal(fred.diagonal(), mux)
    # Circuit on two 4-qubit copies, chronological CNOT, Fredkin, CNOT.
    u = strings(8)
    v = u.copy()
    v[:, 6] *= v[:, 5]
    sel = v[:, 6] == -1
    v[sel, 0], v[sel, 3] = v[sel, 3].copy(), v[sel, 0].copy()
    v[:, 0] *= v[:, 5]
    assert len(np.unique(v, axis=0)) == 256
    assert np.all(2 * v[:, 0] == u[:, 0] * (u[:, 5] + u[:, 6]) + u[:, 3] * (u[:, 5] - u[:, 6]))
    assert np.array_equal(v[:, 0].reshape(16, 16).diagonal(), f4(strings(4)))
    xx = strings(10)
    cubic = ((xx[:, 0] + xx[:, 1]) * f4(xx[:, 2:6]) + (xx[:, 0] - xx[:, 1]) * f4(xx[:, 6:])) // 2
    xx = strings(9)
    fred9 = np.where(xx[:, 0] == 1, f4(xx[:, 1:5]), f4(xx[:, 5:]))
    irr = strings(6)
    selector = np.where(irr[:, 2] * irr[:, 4] == 1, irr[:, 0], irr[:, 1])
    assert selector.sum() == 0
    p = [(strings(2)[:, 1] == s).astype(float) / 2 for s in [1, -1]]
    irr_R = (tensor(p[0], p[0], p[0]) - tensor(p[1], p[1], p[1])) @ selector / 2
    assert irr_R == 0.5 and resp(cubic) == [1] * 10 and resp(fred9) == [1] * 9
    return dict(
        majority_errors_k1_k2=errors,
        majority_k3_error=0,
        parity_means=[maj[parity == j].mean() for j in (1, -1)],
        mux_errors=[1, 0],
        fredkin_R=resp(mux),
        three_gate_R=resp(f4(strings(4))),
        fredkin9_R=resp(fred9),
        CHS10_R=resp(cubic),
        irrelevant_R=irr_R,
    )


def two_copy():
    x = strings(5)
    diff = np.subtract.outer(np.arange(5), np.arange(5)) % 5
    c = np.where(diff == 0, 0, np.where((diff == 1) | (diff == 4), 1, -1))
    tab = x @ c @ x.T
    assert np.max(abs(tab)) == 8
    v, counts = np.unique(tab.diagonal(), return_counts=True)
    assert list(counts) == [10, 12, 10] and resp(tab.diagonal() / 8) == [1] * 5
    ranks = [
        int(np.count_nonzero(abs(np.triu(tab, k)[np.triu_indices(32, k)]) < 8)) for k in (0, 1)
    ]
    assert ranks[0] - ranks[1] == 12
    # S2 arbitrary reflection ranks, including unbalanced readouts.
    d = 4
    idx = np.arange(d * d).reshape(d, d).T.ravel()
    e, t = np.linalg.eigh(np.eye(d * d)[idx])
    rank_checks = []
    for r in (1, 3, 7, 8, 12, 15):
        q = np.linalg.qr(gaussian((16, r)))[0]
        a = np.eye(16) - 2 * q @ q.conj().T
        b = t.T @ twirl(a, d, 2) @ t
        ranks2 = []
        for sign in [1, -1]:
            z = b[np.ix_(e == sign, e == sign)]
            ranks2.append(int(np.linalg.matrix_rank(np.eye(len(z)) - z @ z, tol)))
        assert ranks2[0] == ranks2[1]
        rank_checks.append([r, *ranks2])
    # Unbalanced diagonal reflection with opposite assignments on a swap orbit.
    a = np.diag(np.array([1, 1, -1, 1]))
    assert np.trace(a) == 2 and np.array_equal(twirl(a, 2, 2).diagonal(), [1, 0, 0, 1])
    Es = {r: F(int(abs(strings(r).sum(1)).sum()), 2**r) for r in range(1, 9)}
    assert Es[7] == F(35, 16)
    # Exact certificate. Each 3-subset cut counts directed internal edges 6 times
    # and external edges 10 times among 20 subsets.
    cuts = list(it.combinations(range(6), 3))
    assert {sum(i in k and j not in k for k in cuts) for i, j in it.permutations(range(6), 2)} == {
        6
    }
    assert {sum(i in k for k in cuts) for i in range(6)} == {10}
    # 6X+5Y<=16 and 3X+5Y<=10.
    assert (2 * np.array([6, 5, 16]) + np.array([3, 5, 10])).tolist() == [15, 15, 42]
    cert = F(42, 15 * 3)
    assert cert == F(14, 15)
    xx = strings(7)
    err = 0
    slack = []
    for _ in range(40):
        g = rng.normal(size=(8, 8))
        g = g + g.T
        aug = np.column_stack((np.ones(len(xx)), xx))
        norm = abs(aug @ g @ aug.T).max()
        g /= norm
        direct = np.array(resp((aug @ g @ aug.T).diagonal()))
        est = 2 * (abs(g[1:]).sum(1) - abs(g.diagonal()[1:]))
        err = max(err, np.max(abs(est - direct)))
        j = np.argsort(-direct)[:6] + 1
        mass = abs(g[np.ix_(j, j)]).sum() - abs(g.diagonal()[j]).sum()
        ext = abs(g[np.ix_(j, np.setdiff1d(np.arange(8), j))]).sum()
        slack.append([16 - 6 * mass - 5 * ext, 10 - 3 * mass - 5 * ext])
        assert all(
            np.cumsum(np.sort(direct)[::-1])[r - 1] <= 2 * r / Es[r] + tol for r in range(1, 8)
        )
    assert err < tol and np.min(slack) > -tol
    syl = []
    for r in [2, 4, 8, 16]:
        h = hadamard(r)
        assert np.array_equal(h @ h.T, r * np.eye(r))
        syl.append([r, float(abs(strings(r) @ h).sum(1).max() / r**1.5), 2 * (r - 1) / r**1.5])
    return dict(
        M5_numerator=c,
        denominator=8,
        M5_norm=int(abs(tab).max()) / 8,
        cube_counts=counts,
        defect_ranks=ranks,
        projector_rank_defect_ranks=rank_checks,
        E={k: str(v) for k, v in Es.items()},
        R6_certificate=str(cert),
        min_random_slacks=np.min(slack, axis=0),
        max_response_error=err,
        sylvester=syl,
    )


def orbit_dilation():
    # Two signal qubits plus one unused qubit. B = sum of the six signal
    # eigenvalues / 6. This has zero, fractional, and both endpoint sectors.
    d = 8
    n = d**3
    x = strings(3)[:, :2].sum(1)
    diag = (x[:, None, None] + x[None, :, None] + x[None, None, :]).ravel()
    sector = {j: [[], [], [], []] for j in np.unique(diag)}
    for abc in it.combinations_with_replacement(range(d), 3):
        slots = sector[sum(x[list(abc)])]
        permutations = sorted(set(it.permutations(abc)))
        ind = lambda v: np.ravel_multi_index(v, (d,) * 3)
        vec = np.zeros(n, complex)
        vec[list(map(ind, permutations))] = len(permutations) ** (-0.5)
        slots[0].append(vec)
        if len(permutations) == 6:
            alt = vec.copy()
            for u in permutations:
                alt[ind(u)] *= (-1) ** sum(u[i] > u[j] for i, j in it.combinations(range(3), 2))
            slots[1].append(alt)
        if len(permutations) > 1:
            # Standard sector split by the two non-real 3-cycle eigenvalues.
            for u in permutations:
                orbit = [u[t:] + u[:t] for t in range(3)]
                if u != min(orbit):
                    continue
                v = np.zeros(n, complex)
                v[list(map(ind, orbit))] = np.exp(2j * np.pi * np.arange(3) / 3) / np.sqrt(3)
                slots[2].append(v)
                slots[3].append(v.conj())
    mult = {}
    factors = []

    def pair(u, v, j):
        assert len(u) == len(v)
        factors.extend((a, b, math.sqrt(1 - (j / 6) ** 2)) for a, b in zip(u, v))

    for j, (s, a, v, w) in sector.items():
        r = len(s) - len(a)
        assert r % 4 == 0 and 0 <= r <= 2 * len(v) and len(v) == len(w)
        mult[str(F(int(j), 6))] = [len(s), len(a), len(v), r]
        if j == 0:
            b, h = len(a), r // 2
            pair(s[:b], a, j)
            pair(s[b:], v[:h] + w[:h], j)
            pair(v[h:], w[h:], j)
        if 0 < j < 6:
            sm, am, vm, wm = sector[-j]
            b = len(a)
            pair(s[:b], am, j)
            pair(sm[:b], a, j)
            pair(s[b:], (vm + wm)[:r], j)
            pair(sm[b:], (w + v)[:r], j)
            pair((w + v)[r:], (vm + wm)[r:], j)
    left, right, scale = map(np.array, zip(*factors))
    off = (left.T * scale) @ right.conj()
    b = np.diag(diag / 6)
    a = b + off + off.conj().T
    # Construct U explicitly from the two eigenspaces.
    eig, vec = np.linalg.eigh(a)
    u = vec[:, ::-1].conj().T
    err = dict(
        hermiticity=np.linalg.norm(a - a.conj().T),
        reflection=np.linalg.norm(a @ a - np.eye(n)),
        abs_trace=abs(np.trace(a)),
        twirl=np.linalg.norm(twirl(a, d, 3) - b),
        unitary=np.linalg.norm(u @ u.conj().T - np.eye(n)),
        conjugacy=np.linalg.norm(u.conj().T @ (np.repeat([1, -1], n // 2)[:, None] * u) - a),
    )
    diffs = []
    for r in [1, 2, 8] * 8:
        rho = state(d, r)
        if r == 1:
            assert purity(marginal(rho, [2, 2, 2], [0])) < 1 - 1e-8
        means = rho.diagonal().real @ strings(3)
        prod = np.diag(np.prod((1 + strings(3) * means) / 2, axis=1))
        diffs.append(abs(expectation(a, rho, 3) - expectation(a, prod, 3)) / 2)
    assert max(err.values()) < tol and max(diffs) < tol
    return dict(
        shape=a.shape,
        sectors_a_b_c_r=mult,
        Frobenius_errors=err,
        pairs_tested=len(diffs),
        max_equal_score_probability_gap=max(diffs),
    )


def hp(m):
    # Evaluate all unordered triples with no spectator, integer numerator.
    inp = strings(2 * m)
    d = len(inp)
    x = inp[:, :m]
    w = inp[:, m:] @ hadamard(m)
    counts = {}
    cap = 3 * m * m
    i, j = np.triu_indices(d)
    for k in range(d):
        take = i >= k
        u, v = i[take], j[take]
        z = np.sum(x[k] * w[u] * w[v] + w[k] * (x[u] * w[v] + w[u] * x[v]), axis=1)
        assert np.max(abs(z)) <= cap
        kind = (k == u).astype(int) + (u == v)
        for t in range(3):
            values, nums = np.unique(z[kind == t], return_counts=True)
            for lam, num in zip(values, nums):
                counts.setdefault(int(lam), [0, 0, 0])[2 - t] += int(num)
    assert all(
        p + 4 * a >= s and (lam or (s + p) % 2 == 0)
        for lam, (s, p, a) in counts.items()
        if abs(lam) < cap
    )
    assert sum(map(sum, counts.values())) == math.comb(d + 2, 3)
    result = dict(
        orbit_counts_diag_pair_distinct={str(F(k, cap)): v for k, v in sorted(counts.items())},
        cube_R=resp((x * w * w).sum(1) / m**2),
    )
    if m == 2:
        # Alternative proof. Extract the first sign in each copy. In this
        # labelling there are 8^3 sectors of size 8. No extra qubit anywhere.
        indices = strings(3)
        parity = np.diag(indices.prod(1))
        p = []
        q = []
        for weight in range(4):
            take = np.flatnonzero((indices == -1).sum(1) == weight)
            vec = np.zeros(8)
            vec[take] = len(take) ** (-0.5)
            p.append(vec)
            if len(take) == 3:
                for v0 in ([1, -1, 0], [1, 1, -2]):
                    vec = np.zeros(8)
                    vec[take] = np.array(v0) / np.linalg.norm(v0)
                    q.append(vec)
        j = np.array(p).T @ np.array([q[0], q[2], q[1], q[3]])
        j = j + j.T
        assert np.linalg.norm(twirl(j, 2, 3)) < tol and np.allclose(j @ j, np.eye(8))
        assert not np.any(parity @ j + j @ parity)
        z = np.einsum("ai,bi,ci->abc", x[:8], w[:8], w[:8])
        beta = (z + z.transpose(1, 2, 0) + z.transpose(2, 0, 1)).ravel() / cap
        blocks = beta[:, None, None] * parity + np.sqrt(1 - beta**2)[:, None, None] * j
        # Recover the Hadamard kernel after relabelling the coordinates.
        relabel = np.where(
            indices[:, None, :] == 1,
            np.arange(8**3)[:, None] // np.array([64, 8, 1]) % 8,
            15 - np.arange(8**3)[:, None] // np.array([64, 8, 1]) % 8,
        )
        l1, l2, l3 = relabel.transpose(2, 0, 1)
        vv = (x[l1] * w[l2] * w[l3] + x[l2] * w[l3] * w[l1] + x[l3] * w[l1] * w[l2]).sum(2) / cap
        assert np.allclose(vv, parity.diagonal()[:, None] * beta)
        C = blocks.reshape(8, 8, 8, 2, 2, 2, 2, 2, 2)
        avg = (
            sum(
                C.transpose(tuple(a + 3 * i for i in range(3) for a in perm))
                for perm in it.permutations(range(3))
            )
            / 6
        )
        err = [
            np.linalg.norm(blocks @ blocks - np.eye(8)),
            abs(np.trace(blocks, axis1=1, axis2=2).sum()),
            np.linalg.norm(avg.reshape(-1, 8, 8) - beta[:, None, None] * parity),
        ]
        assert max(err) < tol
        result["no_spectator_dim4096_reflection_trace_twirl_errors"] = err
    return result


def conference():
    # Exhaustive integer certificate for a 12-variable symmetric trilinear form.
    n = 12
    c = np.zeros((n, n), dtype=np.int32)
    c[0, 1:] = 1
    c[1:, 0] = -1
    for i, j in it.permutations(range(1, n), 2):
        c[i, j] = 1 if pow((i - j) % 11, 5, 11) == 1 else -1
    assert np.array_equal(c @ c.T, 11 * np.eye(n)) and np.all(c == -c.T)
    z = strings(n).astype(np.int32)
    y = z[: 2 ** (n - 1)]
    cy = y @ c.T
    peak = 0
    for group in np.array_split(np.arange(len(y)), 128):
        x, cx = y[group, None, :], cy[group, None, :]
        coeff = (x * cy + y * cx) @ c + cx * cy - 3 * x * y
        peak = max(peak, int(np.max(abs(coeff).sum(2))))
    f = (z * ((z @ c.T) ** 2 - 1)).sum(1) / 120
    assert peak == 360 and resp(f) == [1] * 12
    return dict(
        C=c,
        exact_norm_numerator=peak,
        denominator=360,
        pairs=len(y) ** 2,
        cube_R=resp(f),
        unique_cube_values=np.unique(f),
    )


def reset_tests():
    max_err = 0.0
    for r in (1, 2, 12):
        rho = state(16, r)
        v = marginal(rho, [2, 4, 2], [1])
        for tau in (state(2), state(2, 2)):
            post = tensor(tau, marginal(rho, [2, 4, 2], [1, 2]))
            max_err = max(
                max_err,
                abs(purity(marginal(post, [2, 4, 2], [0, 1])) - purity(v) * purity(tau)),
                np.linalg.norm(marginal(post, [2, 4, 2], [1]) - v),
            )
    separable = []
    for _ in range(25):
        a, b = [[state(2, 2) for j in range(3)] for i in range(2)]
        weights = rng.dirichlet(np.ones(3))
        rho = sum(w * tensor(u, v) for w, u, v in zip(weights, a, b))
        gap = purity(marginal(rho, [2, 2], [1])) - purity(rho)
        rhs = sum(
            weights[i] * weights[j] * np.vdot(b[i], b[j]).real * (1 - np.vdot(a[i], a[j]).real)
            for i, j in it.product(range(3), repeat=2)
        )
        max_err = max(max_err, abs(gap - rhs))
        separable.append(gap)
    assert min(separable) >= 0 and max_err < tol
    singlet = pure(np.array([0, 1, -1, 0]) / np.sqrt(2))
    w = (np.eye(4) / 4 + singlet) / 2
    ppt_min = np.linalg.eigvalsh(w.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4))[0]
    assert ppt_min < 0 and purity(w) < 0.5
    # Triple parity example. Walsh-invert the local swap moment distribution.
    s = strings(3)
    table = []
    for dist in [np.ones(8) / 8, (1 + s.prod(1)) / 8]:
        p = np.zeros(8)
        for mask in strings(3):
            use = mask < 0
            coincidences = (s[:, None, use] == s[None, :, use]).all(2)
            p += s[:, use].prod(1) * (dist @ coincidences @ dist) / 8
        assert p.min() > -tol and abs(p.sum() - 1) < tol
        table.append(p)
    return dict(
        max_reset_and_sum_error=max_err,
        min_separable_gap=min(separable),
        mixed_reset_false_positive=1 - purity(I / 2),
        Werner_p_half_delta=purity(w) - 0.5,
        partial_transpose_min=ppt_min,
        joint_local_swap_laws=table,
        joint_TV=np.abs(table[0] - table[1]).sum() / 2,
    )


def adaptive():
    # Actual two-level, non-product effects on a 4 x 2 system. Each second
    # POVM depends on the first coarse outcome, including on the null branch.
    def measurement():
        q = np.linalg.qr(gaussian((8, 8)))[0]
        return [v @ v.conj().T for v in np.split(q, [3], axis=1)]

    def reduced(e):
        return marginal(e, [4, 2], [0]) / 2

    tree = measurement()
    tails = [measurement() for _ in tree]
    err = 0
    law0, law1 = [], []
    for i, e in enumerate(tree):
        for f in tails[i]:
            a, b = reduced(e), reduced(f)
            law0.append(a.trace().real * b.trace().real / 16)
            law1.append((a.trace() * b.trace() + np.trace(a @ b)).real / 20)
            rho = state(4)
            tr = lambda g, h: np.trace(g @ h).real
            err = max(
                err,
                abs(
                    tr(e, tensor(rho, I / 2)) * tr(f, tensor(rho, I / 2)) - tr(a, rho) * tr(b, rho)
                ),
            )
    tv = np.linalg.norm(np.subtract(law0, law1), ord=1) / 2
    assert err < tol and tv <= 1 - 4 / 5 and abs(sum(law1) - 1) < tol
    vals = []
    for t in (2, 3, 4, 5):
        for _ in range(16):
            u = gaussian((t, 3))
            u /= np.linalg.norm(u, axis=1)[:, None]
            g = u.conj() @ u.T
            perm = sum(np.prod(g[np.arange(t), p]) for p in it.permutations(range(t)))
            assert perm.real >= 1 - tol and abs(perm.imag) < tol
            vals.append(perm.real)
    t = 3
    u = u[:t]
    a = tensor(*u)
    sym = np.zeros_like(a)
    for p in it.permutations(range(t)):
        sym += a.reshape((3,) * t).transpose(p).ravel() / math.factorial(t)
    perm = sum(np.prod(g[np.arange(t), p]) for p in it.permutations(range(t)))
    err2 = abs(math.factorial(t) * np.vdot(sym, sym) - perm)
    assert err2 < tol
    eps, delta, nscore = 0.25, 0.05, 7
    k = math.ceil(8 / eps**2 * math.log(2 * nscore / delta))
    assert 2 * nscore * math.exp(-k * eps**2 / 8) <= delta
    return dict(
        tree_max_error=err,
        tree_tv=tv,
        tv_upper=0.2,
        min_permanent=min(vals),
        sym_permanent_error=err2,
        swap_pairs_for_M7_eps025_delta005=k,
        T_strict_lower={m: math.sqrt(2 / 3 - 16 * 2.0 ** (-m)) * 2**m for m in (5, 6, 8, 12)},
    )


def haar_formula(m, s, p):
    # All arithmetic through the exact covariance sum uses rational weights.
    t = (1 - F(str(p))) ** 2
    d = 4**m
    S = (1 + 3 * t) ** s - 1
    W = (1 + 3 * t * t) ** s - 1
    H = (1 + 6 * t - 3 * t * t) ** s - 1 - 2 * S
    mu = (d + 1 + S) / (2**s * (d + 1))
    rv = 2 * (d * (d + 1) * W + (d + 1) * H - S * S) / ((d + 2) * (d + 3) * (d + 1 + S) ** 2)
    assert 0 <= rv <= F(4, d)
    return float(mu), float(rv)


def haar_samples(m, samples):
    # Expand two successive depolarising channels as a mixture of
    # keeping and replacing each qubit. This uses only subsystem purities.
    n = 2 * m
    psi = gaussian((samples, 2**n))
    psi /= np.linalg.norm(psi, axis=1)[:, None]
    psi = psi.reshape((samples,) + (2,) * n)
    sums = [np.zeros((samples, n + 1)), np.zeros((samples, m + 1))]
    cuts = {}
    for j in range(m + 1):
        for group in it.combinations(range(n), j):
            rest = tuple(i for i in range(n) if i not in group)
            if j == m and rest in cuts:
                val = cuts[rest]
            elif j == 0:
                val = np.ones(samples)
            else:
                axes = [0] + [1 + i for i in group + rest]
                a = psi.transpose(axes).reshape(samples, 2**j, -1)
                red = a @ a.conj().swapaxes(1, 2)
                val = (abs(red) ** 2).sum((1, 2))
                if j == m:
                    cuts[group] = val
            sums[0][:, j] += val
            if j < m:
                sums[0][:, n - j] += val
            if all(i < m for i in group):
                sums[1][:, j] += val
    records = {}
    for p in (0.0, 0.08, 0.17, 0.24, 0.46, 0.72, 1.0):
        t = (1 - p) ** 2
        row = {}
        for tag, tot, s in zip(("edge", "node"), sums, (n, m)):
            coefs = [t**j * ((1 - t) / 2) ** (s - j) for j in range(s + 1)]
            values = tot @ coefs
            mu, rv = haar_formula(m, s, p)
            emp = values.mean()
            emp_rv = values.var(ddof=1) / emp**2
            # Delta-method uncertainty, including the estimated denominator.
            q = values / emp - 1
            se = (q * q - 2 * emp_rv * q).std(ddof=1) / math.sqrt(samples)
            zmean = (emp - mu) / math.sqrt(rv * mu**2 / samples) if rv else None
            zrv = (emp_rv - rv) / se if rv and se else None
            if not rv:
                assert np.max(abs(values - mu)) < tol
            row[tag] = dict(
                mean=mu,
                empirical_mean=emp,
                relative_variance=rv,
                empirical_relative_variance=emp_rv,
                z_mean=zmean,
                approx_z_relvar=zrv,
            )
        records[str(p)] = row
    return dict(samples=samples, unconditioned=True, p=records)


def cut_purity(psi, n, sites):
    order = list(sites) + [i for i in range(n) if i not in sites]
    v = psi.reshape((2,) * n).transpose(order).reshape(2 ** len(sites), -1)
    return purity(v @ v.conj().T)


def lattices():
    """Compare two eight-site Hamiltonians and two graph states.

    The minus_XZX_minus_g_Z branch uses the paper's Hamiltonian after
    a Hadamard on each site. The YY branch uses a different interaction.
    """
    n = 8
    a, b, c = [np.zeros((2**n, 2**n)) for _ in range(3)]

    def term(labels):
        return tensor(*(labels.get(j, I) for j in range(n))).real

    for i in range(n):
        a -= term({(i - 1) % n: X, i: Z, (i + 1) % n: X})
        b += term({i: Y, (i + 1) % n: Y})
        c -= term({i: Z})
    out = {}
    for model, mat in (("minus_XZX_plus_g_YY", b), ("minus_XZX_minus_g_Z", c)):
        out[model] = {}
        for g in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            e, v = np.linalg.eigh(a + g * mat)
            psi = v[:, 0]
            assert np.linalg.norm((a + g * mat) @ psi - e[0] * psi) < tol
            p = [cut_purity(psi, n, range(j)) for j in (1, 2, 4, 8)]
            out[model][str(g)] = dict(
                E0=e[0],
                gap=e[1] - e[0],
                multiplicity=int((abs(e - e[0]) < tol).sum()),
                c1_c2_c4_c8=p,
                adjacent_Delta_by_block_1_2_4=np.diff(p),
            )
    # Connected 12-site graph state. Block-local edges are added afterwards.
    links = [(0, 3), (4, 6), (5, 7), (8, 9)] + [(i, i + 1) for i in range(12) if i % 3 != 2]
    bits = ((1 - strings(12)) // 2).T
    psi = (-1.0) ** sum(bits[i] * bits[j] for i, j in links) / 64
    node = [cut_purity(psi, 12, range(i, i + 3)) for i in range(0, 12, 3)]
    edges = [cut_purity(psi, 12, range(i, i + 6)) for i in range(0, 9, 3)]
    assert np.allclose(node, [0.5, 0.125, 0.125, 0.5]) and np.allclose(edges, [0.25] * 3)
    out["connected_graph"] = dict(
        edges=links,
        node=node,
        pair=edges,
        reset_left=np.subtract(edges, node[1:]),
        reset_right=np.subtract(edges, node[:-1]),
    )
    # Eight-site open version, two qubits per block, nonmaximal outer links.
    prob = (1 + 1 / np.sqrt(2)) / 2
    pair = lambda t: np.array([np.sqrt(t), 0.0, 0.0, np.sqrt(1 - t)])
    plus = np.ones(2) / np.sqrt(2)
    psi = tensor(plus, pair(prob), pair(0.5), pair(prob), plus)
    zz = ((1 - strings(8)) // 2).T
    psi *= (-1.0) ** sum(zz[i] * zz[i + 1] for i in range(0, 8, 2))
    node = [cut_purity(psi, 8, range(i, i + 2)) for i in range(0, 8, 2)]
    edges = [cut_purity(psi, 8, range(i, i + 4)) for i in range(0, 6, 2)]
    assert np.allclose(node, [0.75, 0.375, 0.375, 0.75]) and np.allclose(edges, [0.5, 0.5625, 0.5])
    out["open_weighted_links"] = dict(
        node=node,
        pair=edges,
        reset_left=np.subtract(edges, node[1:]),
        reset_right=np.subtract(edges, node[:-1]),
    )
    return out


def rank2(rows):
    pivots = {}
    for r in rows:
        a = int(r)
        while a:
            j = a.bit_length()
            if j not in pivots:
                pivots[j] = a
                break
            a ^= pivots[j]
    return len(pivots)


def failure(n, t):
    return 1 - math.prod((1 - F(2**j, 2**t)) for j in range(n))


def bell():
    error, sign_error = 0.0, 0.0
    for n in (1, 2, 3):
        d = 2**n
        labels = list(it.product(range(4), repeat=n))
        paulis = [tensor(*([I, X, Z, Y][i] for i in u)) for u in labels]
        codes = np.array(labels)
        x, z = codes % 2, codes // 2
        signs = (-1.0) ** (x @ z.T + z @ x.T + (x * z).sum(1)[None, :])
        # Each Bell vector is (I tensor P_k)|Phi>.
        mat = np.array([a.T.reshape(-1) for a in paulis]) / np.sqrt(d)
        probs = lambda rho: np.einsum("ij,ij->i", mat.conj() @ tensor(rho, rho), mat).real
        g = state(d * 2, 3)
        rho = marginal(g, [d, 2], [0])
        means = np.array([np.trace(p @ rho).real for p in paulis])
        random_law = probs(rho)
        error = max(error, np.max(abs(random_law - signs @ (means**2) / (d * d))))
        for j, p in enumerate(paulis[1:], 1):
            plus, minus = [(np.eye(d) + s * p) / d for s in (1, -1)]
            expected = (1 + signs[:, j]) / (d * d)
            error = max(
                error, abs(probs(plus) - expected).max(), abs(probs(minus) - expected).max()
            )
            sign_error = max(sign_error, abs(probs(p @ rho @ p) - random_law).sum() / 2)
            q = next(q for q in paulis if not np.any(p @ q + q @ p))
            assert abs(np.trace(p @ (plus - q @ plus @ q)) - 2) < tol
    assert max(error, sign_error) < tol

    # Enumerate all outcome strings for four Bell pairs and one visible
    # qubit, including failures caused by insufficient rank.
    def decode(records):
        diff = [u ^ records[0] for u in records[1:]]
        r = rank2(diff)
        if r == 2:
            return 0
        if r < 1:
            return -1

        # Label (x,z) stored as 2*z+x. Symplectic product interchanges columns.
        def bracket(a, u):
            return ((a & 1) * (u >> 1)) ^ ((a >> 1) * (u & 1))

        (normal,) = [a for a in range(1, 4) if not any(bracket(a, u) for u in diff)]
        return normal if bracket(normal, records[0]) == int(normal == 3) else 0

    decoder = {}
    for label in range(4):
        alphabet = [
            u
            for u in range(4)
            if (((label & 1) * (u >> 1)) ^ ((label >> 1) * (u & 1))) == int(label == 3)
        ]
        count = sum(decode(sample) != label for sample in it.product(alphabet, repeat=4))
        measured = F(count, len(alphabet) ** 4)
        target = failure(1, 3) if label else failure(2, 3) - F(3, 16) * (1 - failure(1, 3))
        assert measured == target
        decoder[label] = str(measured)
    tests = []
    for h, t in [(1, 3), (2, 3), (3, 4), (4, 4)]:
        fail = sum(rank2(rows) < h for rows in it.product(range(2**h), repeat=t))
        assert F(fail, 2 ** (h * t)) == failure(h, t)
        tests.append([h, t, str(failure(h, t))])
    bounds = []
    for n in (1, 2, 4, 10, 30):
        for delta in (0.25, 0.05, 0.01):
            k = 2 * n + math.ceil(math.log2(2 / delta))
            f0, f1 = [float(failure(h, k - 1)) for h in (2 * n, 2 * n - 1)]
            assert f0 <= delta and f1 <= delta / 2
            bounds.append([n, delta, k, f0, f1])
    return dict(
        max_Bell_error=error,
        max_flip_TV=sign_error,
        conditional_sign_change=2,
        exact_decoder_errors_n1_K4=decoder,
        enumerated_dim_t_failure=tests,
        n_delta_K_rank_failure_null_alt=bounds,
    )


def export(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


if __name__ == "__main__":
    results = dict(
        seed=SEED,
        numpy=np.__version__,
        D1_1=check_polarization(),
        architectures=architecture(),
        two_copy=two_copy(),
        S3=orbit_dilation(),
        HP={m: hp(m) for m in [2, 4]},
        conference_12=conference(),
        reset=reset_tests(),
        adaptive=adaptive(),
        haar={m: haar_samples(m, 8192) for m in (2, 3, 4)},
        lattice=lattices(),
        pauli=bell(),
        thresholds=dict(
            Haar_witness=1 - math.sqrt((math.sqrt(8) - 1) / 3),
            Haar_cost=1 - math.sqrt((2**1.75 - 1) / 3),
            Bell_witness=1 - 3 ** (-0.25),
            Bell_cost=1 - ((math.sqrt(8) - 1) / 3) ** 0.25,
        ),
    )
    for metric in ("z_mean", "approx_z_relvar"):
        vals = [
            abs(e[metric])
            for mm in results["haar"].values()
            for r in mm["p"].values()
            for e in r.values()
            if e[metric] is not None
        ]
        results["max_abs_" + metric] = max(vals)
        assert max(vals) < 7
    results["seconds"] = round(time.perf_counter() - start, 4)
    output = output_file()
    output.write_text(json.dumps(results, default=export, indent=2, allow_nan=False) + "\n")
    print("All checks passed in %.3f seconds" % results["seconds"])
