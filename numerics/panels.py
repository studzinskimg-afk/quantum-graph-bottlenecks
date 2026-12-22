"""Independent computations for the manuscript figures and Bell example. Run with Python 3 and NumPy, without -O."""

from _paths import result_path
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
from fractions import Fraction as F
import itertools, json, math
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
out = {}


def bell_example():
    def success(n, p, q):
        return (
            sum(
                math.comb(n, k) * max(p**k * (1 - p) ** (n - k), q**k * (1 - q) ** (n - k))
                for k in range(n + 1)
            )
            / 2
        )

    t = F(19, 20) ** 2
    a = success(20, F(1, 2), (1 + t) / 2)
    b = success(2, (1 + F(1, 1024)) / 2, (1 + ((1 + 3 * t * t) / 4) ** 5) / 2)
    assert round(float(a), 5) == 0.99589 and round(float(b), 5) == 0.64591
    out["Bell_four_copies"] = [float(a), float(b)]


def graph_purities():
    # 12-qubit graph-state signs, no use of formula 2^-j.
    bits = np.arange(4096, dtype=np.int64)
    x = [(bits >> i) & 1 for i in range(12)]
    edges = [(i, i + 1) for i in range(12) if i % 3 != 2] + [(1, 4), (3, 6), (5, 8), (7, 10)]
    phase = sum(x[i] * x[j] for i, j in edges) % 2
    signs = (1 - 2 * phase).reshape((8,) * 4)

    def purity(sub):
        rest = [i for i in range(4) if i not in sub]
        mat = signs.transpose(list(sub) + rest).reshape(8 ** len(sub), -1)
        return F(int(np.sum((mat @ mat.T) ** 2)), 4096**2)

    nodes = [purity([i]) for i in range(4)]
    pairs = [purity([i, i + 1]) for i in range(3)]
    assert nodes == [F(1, 2), F(1, 8), F(1, 8), F(1, 2)] and pairs == [F(1, 4)] * 3
    out["chain"] = {"node": list(map(str, nodes)), "adjacent": list(map(str, pairs))}


def transverse():
    # Direct bit flip matrix of H and fourth powers of singular values.
    N = 8
    cols = np.arange(1 << N)
    base = np.zeros((1 << N, 1 << N))
    field = np.zeros_like(base)
    for i in range(N):
        a, b = (i - 1) % N, (i + 1) % N
        base[cols ^ (1 << i), cols] = 2 * (((cols >> a) ^ (cols >> b)) & 1) - 1
        field[cols ^ (1 << i), cols] = -1
    result = []
    for j in range(45):
        H = base + j / 20 * field
        energy, U = np.linalg.eigh(H)
        psi = U[:, 0]

        def purity(n):
            return float(sum(np.linalg.svd(psi.reshape(2**n, -1), compute_uv=False) ** 4))

        d2 = purity(4) - purity(2)
        d4 = 1.0 - purity(4)
        gap = float(energy[1] - energy[0])
        assert gap > 1e-4 and d4 > 0 and (d2 < 0 if j > 0 else abs(d2) < 1e-12)
        result.append([j / 20, d2, d4, gap])
    assert [round(r[1], 5) for r in result[::10]] == [0.0, -0.02658, -0.04726, -0.02499, -0.01059]
    assert [round(r[2], 5) for r in result[::10]] == [0.75, 0.73248, 0.53834, 0.28423, 0.15413]
    out["cluster_g_d2_d4_gap"] = result


def pauli():
    # Exhaustive GF(2)^2 decoder for K'=4 pairs. Conditional, not Monte Carlo.
    trials = 4

    def bracket(u, v):
        return ((u & 1) * (v >> 1)) ^ ((u >> 1) * (v & 1))

    planes = {a: [k for k in range(4) if bracket(a, k) == int(a == 3)] for a in range(1, 4)}

    def decide(seq):
        dif = {seq[0] ^ i for i in seq}
        if len(dif) == 1:
            return -1
        if len(dif) > 2:
            return 0
        return next((a for a, items in planes.items() if set(seq) == set(items)), 0)

    fail = []
    for a in range(4):
        items = planes[a] if a else list(range(4))
        errors = sum(decide(seq) != a for seq in itertools.product(items, repeat=trials))
        fail.append(str(F(errors, len(items) ** trials)))
    assert fail == ["23/128"] + ["1/8"] * 3
    out["Pauli_nA1_K4_errors_null_then_XZY"] = fail
    X = np.array([[0, 1], [1, 0]], complex)
    Z = np.diag([1.0, -1.0])
    Y = 1j * X @ Z
    E = (np.eye(2) + (X + Y + Z) / np.sqrt(3)) / 2
    for A in [X, Y, Z]:
        for s in (1, -1):
            rho = (np.eye(2) + s * A) / 2
            assert np.isclose(
                np.trace((E if s == 1 else np.eye(2) - E) @ rho), (1 + 1 / np.sqrt(3)) / 2
            )
            assert np.isclose(1 - np.trace(rho @ rho), 0.0)
            assert np.isclose(np.trace(rho @ (np.eye(2) - rho)), 0.0)
    out["Pauli_reversal_known_1copy_success"] = (1 + 1 / math.sqrt(3)) / 2
    out["Pauli_reversal_unknown_2xSWAP_error"] = [0, 0.25]


def noise():
    def limit_power(x, c):
        return 1 - math.sqrt((x - 1) / 3) ** c

    out["noise_thresholds"] = {
        "record_vs_single_lb": limit_power(2**1.75, 1),
        "witness": limit_power(2**1.5, 1),
        "weighted_vs_single_lb": limit_power(2**1.5, 0.5),
        "asymptotic_h2": limit_power(2, 1),
    }
    out["m5_thresholds"] = [limit_power((32 * math.sqrt(c) - 1) ** 0.2, 1) for c in (10, 1)]
    # At m=5, enumerate the hub purchase and the residual independent choices.
    # On a bipartite graph an extreme optimum is integral.
    phases = {}
    for i in range(260):
        p = F(3 * i, 5 * 259)
        R = (((1 + 3 * (1 - p) ** 2) ** 5 + 1) / 32) ** 2
        opt = min((R if u else min(1, R) * 10) + 10 * min(R, 1) for u in (0, 1))
        assert opt == min(R, 10) + 10 * min(R, 1)
        z = "edge" if R > 10 else "hybrid" if R > 1 else "node"
        phases[z] = phases.get(z, 0) + 1
    out["cover_grid_counts"] = phases
    h = F(19, 16)
    caps = []
    for m in range(5, 43):
        L = 2**m
        d = L * L
        a = (h**m - 1) / (L * (d + 1))
        e = (h ** (2 * m) - 1) / (d * (d + 1))
        R0 = F((L + 1) ** 2 * (L - 1), L)
        t1 = 22 * math.ceil(24 * R0 / a)
        t2 = (2 + 20 * (L + 1)) * math.ceil(24 / a)
        lower = F(28, 10**6) / (a * a + e * e)
        g = e - 2 * a / L
        pos = (1 - F(8 * L, d + 1)) / (6 * (2 * a / F(L - 1, L) + g / F(d - 1, d)))
        assert min(t1, t2) > pos
        caps.append([m, t1, t2, float(lower), float(pos), t1 < lower, t2 < lower])
    assert [row[0] for row in caps if row[-2]] == list(range(33, 43))
    assert [row[0] for row in caps if row[-1]] == list(range(14, 43))
    out["copy_m_fresh_joint_recLB_posLB_freshCross_jointCross"] = caps
    out["graphs_2_to_5"] = sum(2 ** math.comb(k, 2) - 1 for k in range(2, 6))
    assert out["graphs_2_to_5"] == 1094


if __name__ == "__main__":
    bell_example()
    graph_purities()
    transverse()
    pauli()
    noise()
    result_path("panels").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v if len(str(v)) < 350 else f"{len(v)} rows" for k, v in out.items()})
