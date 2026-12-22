"""Recompute the graph LP and check it against exact flows and independent enumeration."""

from _paths import result_path
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import math, json, subprocess, sys, runpy, hashlib, platform
from pathlib import Path
from itertools import combinations, product
from fractions import Fraction as F
from decimal import Decimal as D, getcontext
from collections import Counter, deque
import numpy as np
import scipy

getcontext().prec = 75
if not __debug__:
    raise RuntimeError("Run without -O")
here = Path(__file__).resolve().parent
src = here / "cover.py"
golden = here.parent / "reference" / "cover.json"
ref = json.loads(golden.read_text())
out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()


def compare(x, y, path=""):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), path
        return sum(compare(v, y[k], path + "/" + k) for k, v in x.items())
    if isinstance(x, list):
        assert len(x) == len(y), path
        return sum(compare(v, a, path + "/" + str(k)) for k, (v, a) in enumerate(zip(x, y)))
    if isinstance(x, float):
        assert math.isclose(x, y, rel_tol=2e-10, abs_tol=1e-13), (path, x, y)
    else:
        assert x == y, (path, x, y)
    return 1


# A fresh process computes the LP and seeded simulations. Read the new output
# before independently checking it by flows, enumeration, and matrix identities.
subprocess.run([sys.executable, "-B", str(src)], check=True)
rep = result_path("cover")
out["replay"] = {
    "input_sha256": sha(src),
    "original": sha(golden),
    "replay": sha(rep),
    "byte_identical": rep.read_bytes() == golden.read_bytes(),
    "values_compared": compare(ref, json.loads(rep.read_text())),
}
original = runpy.run_path(str(src))
print(out["replay"], flush=True)


# Rational flow on a bipartite double cover. Capacities in edge-cost units.
# Left copy of v is paid for on the sink side and right copy on the source
# side. Average the two versions of each variable to get an LP solution.
def flow(n, E, R):
    s, t = 2 * n, 2 * n + 1
    C = [{} for _ in range(t + 1)]

    def arc(u, v, c):
        C[u][v] = c
        C[v][u] = 0

    for v in range(n):
        arc(s, v, R.numerator)
        arc(v + n, t, R.numerator)
    for u, v in E:
        arc(u, v + n, R.denominator)
        arc(v, u + n, R.denominator)
    val = 0
    while True:
        todo = deque([s])
        back = {s: None}
        while todo and t not in back:
            u = todo.popleft()
            for v, c in C[u].items():
                if c and v not in back:
                    back[v] = u
                    todo.append(v)
        if t not in back:
            break
        v = t
        path = []
        while v != s:
            u = back[v]
            path.append((u, v))
            v = u
        add = min(C[u][v] for u, v in path)
        for u, v in path:
            C[u][v] -= add
            C[v][u] += add
        val += add
    X = [int(v not in back) + int(v + n in back) for v in range(n)]
    Y = [max(2 - X[u] - X[v], 0) for u, v in E]
    assert sum(X) * R.numerator + sum(Y) * R.denominator == val
    ans = F(val, 2 * R.denominator)
    assert sum(x >= 1 for x in X) * R + Y.count(2) <= 2 * ans
    return ans


def bipartite(n, E):
    adj = [[] for _ in range(n)]
    for i, j in E:
        adj[i].append(j)
        adj[j].append(i)
    b = {}
    for i in range(n):
        if i in b:
            continue
        b[i] = 0
        todo = [i]
        while todo:
            u = todo.pop()
            for v in adj[u]:
                if v not in b:
                    b[v] = 1 - b[u]
                    todo.append(v)
                if b[v] == b[u]:
                    return False
    return True


def params(m, p):
    t = (1 - F(p)) ** 2
    L = 2**m
    d = L * L
    h = 1 + 3 * t
    return (h**m - 1) / (L * (d + 1)), (h ** (2 * m) - 1) / (d * (d + 1))


def graph_checks():
    vals = ref["breakthrough1_lp"]
    grid = [0, 0.15, 0.35, 1 - 1 / math.sqrt(3), 0.60]
    got = []
    hi = iter(vals["highlighted_instances"])
    nb = 0
    worst = 0
    closed = 0
    for name, n, E, decl, kind in original["make_graphs"]():
        assert len(set(tuple(sorted(e)) for e in E)) == len(E)
        assert all(u != v and min(u, v) >= 0 and max(u, v) < n for u, v in E)
        bip = bipartite(n, E)
        assert bip == decl, (name, bip, decl)
        nb += bip
        deg = Counter(v for pair in E for v in pair)
        B = len(E)
        mx = max(deg.values())
        for i, p in enumerate(grid):
            if i == 3:
                a, e = F(31, 32 * 1025), F(1023, 1024 * 1025)
            else:
                a, e = params(5, str(p))
            R = (e / a) ** 2
            val = flow(n, E, R)
            opt = val / e**2
            pars = original["noise_params"](5, p)
            measured = original["solve_fractional_cover_lp"](n, E, pars["a_m"], pars["e_m"])
            for k in ("lambda_primal", "lambda_dual"):
                err = abs(measured[k] / float(opt) - 1)
                worst = max(worst, err)
                assert err < 2e-12
            assert measured["max_half_int_err"] == 0
            if bip:
                assert measured["max_int_err"] == 0
            V, Y = measured["V0_size"], measured["E0_size"]
            rounded = V * R + Y
            assert val <= rounded <= (1 if bip else 2) * val
            # Expected values from the actual edge and vertex capacities.
            cf = None
            if len(set(deg.values())) == 1:
                cf = min(len(deg) * R / 2, B)
            elif name == "K_3_8" or name == "K_1_8":
                cf = B * min(R / mx, 1)
            elif kind == "star_plus_matching":
                cf = min(R, mx) + (B - mx) * min(R, 1)
            elif name == "Broom_8_6":
                cf = min(R + 2 * min(R, 2) + min(R, 1), 8 * min(R, 1) + 3 * min(R, 2))
            if cf is not None:
                assert val == cf, (name, val, cf)
                closed += 1
            ratio = val * (1 + mx / R) / B
            assert ratio >= 1
            if name in [
                "K_5",
                "C_5",
                "Petersen",
                "K_3_8",
                "K_1_6_U_M_3",
                "K_1_10_U_M_10",
                "Broom_8_6",
            ]:
                q = next(hi)
                assert q["graph"] == name and q["p"] == round(p, 6)
                assert q["h"] == round(1 + 3 * (1 - p) ** 2, 6)
                assert (q["V0_size"], q["E0_size"]) == (V, Y)
                assert math.isclose(q["lambda_star"], float(opt), rel_tol=2e-12)
                for k, v in [
                    ("rounding_ratio", rounded / val),
                    ("improvement_over_eq_graphcost", ratio),
                ]:
                    assert abs(q[k] - float(v)) <= 5.001e-7
            got.append([name, p, bip, V, Y, float(opt), float(rounded / val), float(ratio)])
    assert next(hi, None) is None and len(got) == 80
    # Compare exact flows with direct enumeration for all graphs through five nodes.
    small = 0
    for n in range(2, 6):
        edges = list(combinations(range(n), 2))
        points = list(product(range(3), repeat=n))
        loads = np.array([[max(2 - X[i] - X[j], 0) for i, j in edges] for X in points], dtype=int)
        counts = np.array(list(map(sum, points)))
        integral = np.array([1 not in X for X in points])
        for bits in product(range(2), repeat=len(edges)):
            if not any(bits):
                continue
            E = [edge for edge, b in zip(edges, bits) if b]
            bip = bipartite(n, E)
            y = loads @ bits
            for R in [F(1, 10), F(1), F(3, 2), F(2), F(17, 2)]:
                c = R.numerator * counts + R.denominator * y
                assert flow(n, E, R) == F(int(c.min()), 2 * R.denominator)
                if bip:
                    assert c[integral].min() == c.min()
                assert c[integral].min() <= 2 * c.min()
                small += 1
    out["graphs"] = {
        "bipartite_instances": 5 * nb,
        "additional_small_graph_weight_cases": small,
        "exact_family_checks_including_broom": closed,
        "max_relative_lp_error_vs_exact": worst,
        "columns": [
            "graph",
            "p",
            "bipartite",
            "rounded_vertices",
            "rounded_edges",
            "lambda_exact_as_float",
            "rounding_ratio",
            "previous_bound_ratio",
        ],
        "rows": got,
    }
    print("Exact graph cases", len(got), small, "bipartite", nb * 5, flush=True)


graph_checks()


def constants():
    beta = F(256, 1025)
    sig = F(1023, 1024)
    v = F(2, 15) + F(2, 1024)
    det = (1 - beta) * sig**2 / (648 * (F(301, 100) ** 4 - 1))
    loc = (1 - beta) * sig * 512 / (576 * 544 * 1025)
    xi = 128 * v / (49 * (1 - beta))
    exact = [5, beta, sig, det, loc / 3, loc / (1 + v), xi, F(1, 40)] + [
        xi / 2 + F(j, 160) for j in (6, 8, 8, 9)
    ]
    obj = ref["breakthrough1_constants"]
    assert len(exact) == len(obj)
    for v0, r in zip(exact, obj.values()):
        assert math.isclose(float(v0), r, rel_tol=1e-14)
    out["constants"] = {key: str(v0) for key, v0 in zip(obj, exact)}
    assert F("1.4e-5") < det < F("1.425070e-5") and loc / (1 + v) > F("1e-6")
    assert max(exact[-4:]) < F(1, 3)
    for b, g in [(F(1, 32), F("3.01")), (F(1, 2), F(4))]:
        assert (2 * g - 6) * (g * g - (1 + 3 * b * b) / (1 - b * b)) >= 16 * b * b / (1 - b * b)


constants()

# Form all Pauli coefficients by the local change of operator basis, independently
# of the partial-trace/subset and local density-channel code in the supplied test.
P = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])], complex)


def pauli(rho):
    n = len(rho).bit_length() - 1
    order = sum(([k, n + k] for k in range(n)), [])
    r = rho.reshape([2] * (2 * n)).transpose(order).reshape(-1, 4)
    for _ in range(n):
        r = (P.conj().reshape(4, 4) @ r.T).reshape(-1, 4)
    return r.reshape([4] * n)


def weighted(p, n):
    v = np.ones(1)
    for _ in range(n):
        v = np.kron(v, [1] + [(1 - p) ** 2] * 3)
    return v


def pair_stats(psi, m, p):
    L = 2**m
    w = weighted(p, m)
    c = np.abs(pauli(np.outer(psi, psi.conj())).reshape(L * L, L * L)) ** 2
    return np.array([c[:, 0].sum() / L, w @ c[:, 0] / L, c[0, :] @ w / L, w @ c @ w / L**2])


def random_states(m, p, seed, n):
    rng = np.random.default_rng(seed)
    ans = []
    skip = 0
    while len(ans) < n:
        z = rng.standard_normal((2, 4**m))
        psi = (z[0] + 1j * z[1]) / np.linalg.norm(z)
        r = pair_stats(psi, m, p)
        if r[0] <= 0.25:
            ans.append(r)
        else:
            skip += 1
    return np.array(ans), skip


def matrix_checks():
    s = ref["breakthrough2_matrices"]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    signs = np.array(list(product([1, -1], repeat=4)))
    mu = np.array([0.12, -0.09, 0.15, -0.07])
    nu = np.array([0.11, -0.14, 0.08, -0.10])

    def law(mu, nu):
        return (
            1 + signs @ mu + np.array([signs[:, i] * signs[:, j] for i, j in edges]).T @ nu
        ) / 16

    A = law(mu, nu)
    assert np.isclose(A.min(), s["c4_rho_lin_min_eig"])
    # stochastic bit flip with probability p/2
    k = np.array([[0.9, 0.1], [0.1, 0.9]])
    mat = np.kron(np.kron(k, k), np.kron(k, k))
    mx = 0.0
    for pattern in product([-1, 1], repeat=8):
        prob = mat @ law(mu * pattern[:4], nu * pattern[4:])
        au = (signs.T @ prob) ** 2 / 2
        ge = np.array([((signs[:, i] * signs[:, j]) @ prob) ** 2 / 4 for i, j in edges])
        mx = max(mx, max(abs(au - 0.8**2 * mu**2 / 2)), max(abs(ge - 0.8**4 * nu**2 / 4)))
    # Orthogonal Pauli sectors, variable noise, including support boundaries.
    b = np.eye(4).ravel() / 2
    clean = [np.diag([0.25] * 4 + [0] * 12), np.diag([0.25, 0, 0, 0] * 4), np.outer(b, b)]
    C = np.stack([pauli(r).real.reshape(16, 16) for r in clean])
    C[:, 0, 0] = 0
    assert np.count_nonzero((C != 0).sum(axis=0) > 1) == 0
    w0 = np.array([0.25, 0.3, 0.35])
    amp = np.eye(16) * (0.1 / 16) + np.tensordot(w0, clean, axes=1)
    assert abs(np.linalg.eigvalsh(amp)[0] - s["edge_sigma_amp_min_eig"]) < 1e-14
    wtests = (
        [w0] + list(np.eye(3)) + list(np.random.default_rng(4137).dirichlet(np.ones(4), 96)[:, :3])
    )
    err = 0.0
    for w in wtests:
        z = np.tensordot(w, C, axes=1) ** 2
        for p in (0, 0.2, 0.5, 0.99):
            v = weighted(p, 2)
            t = (1 - p) ** 2
            y = [v @ z[:, 0] / 4, z[0, :] @ v / 4, v[1:] @ z[1:, 1:] @ v[1:] / 16]
            goal = np.array([((1 + t) ** 2 - 1) / 4] * 2 + [((1 + 3 * t * t) ** 2 - 1) / 16]) * w**2
            err = max(err, max(abs(y - goal)))
    # A legitimate C4 with matching 01,23 has cross edges 02,13 in this order.
    mat2 = np.array([[0.95, 0.05], [0.05, 0.95]])
    channel = np.kron(mat2, mat2)

    def cross(a, b):
        states = [channel @ np.array([(1 + 3 * l) / 4] + [(1 - l) / 4] * 3) for l in (a, b)]
        marginal = np.kron(*states).reshape([2] * 4).sum(axis=(1, 3))
        return (1 + np.sum(marginal**2)) / 2

    coeff = cross(1, 1) - cross(1, 0) - cross(0, 1) + cross(0, 0)
    assert abs(coeff - s["c4_cross_edge_x1x2_coeff"]) < 1e-14
    errX = max(
        abs(cross(a, b) - 0.5 - 0.5 * (0.5 + 0.405 * a * a) * (0.5 + 0.405 * b * b))
        for a, b in product([-0.2, 0, 0.4, 0.5, 1], repeat=2)
    )
    assert max(mx, err, errX) < 1e-13
    out["matrices"] = {
        "sign_flips": 256,
        "max_error": float(mx),
        "reference_tests": 4 * len(wtests),
        "reference_error": float(err),
        "cross_mixed_coefficient": float(coeff),
        "cross_error": float(errX),
    }


matrix_checks()


def haar_checks():
    r = ref["breakthrough2_haar_checks"]
    gen = np.random.default_rng(20261218)
    res = []
    for row in r["maximally_entangled_checks"]:
        m, p, N = (row[k] for k in ["m", "p", "n_samples"])
        L = 2**m
        d = L * L
        y = []
        mx = 0
        for _ in range(N):
            # draw matching seeded QR streams, evaluate with Pauli transforms
            z = gen.normal(size=(2, L, L))
            q, R = np.linalg.qr((z[0] + 1j * z[1]) / math.sqrt(2))
            u = q * np.sign(R.diagonal().real)
            _, a, b, c = pair_stats(u.flatten() / math.sqrt(L), m, p)
            mx = max(mx, abs(a - 1 / L), abs(b - 1 / L))
            y.append(c - 1 / d)
        w = weighted(p, m)
        mean = w[1:].sum() ** 2 / (d * (d - 1))
        se = np.std(y, ddof=1) / math.sqrt(N)
        z = abs(np.mean(y) - mean) / se
        assert mx < 1e-13
        for k, v in zip(
            ["exact_mu_me", "empirical_mean_gamma", "empirical_se", "z_score"],
            [mean, np.mean(y), se, z],
        ):
            assert math.isclose(v, row[k], abs_tol=1e-10, rel_tol=1e-10), (k, v, row[k])
        res.append([m, p, N, float(mx), float(np.mean(y)), float(z)])
    r5 = r["conditioned_haar_m5_p05"]
    x, skip = random_states(5, 0.5, 20261219, 30)
    a, e = params(5, "0.5")
    g = float(e - a / 16)
    u, v = x[:, 1] - 1 / 32, x[:, 2] - 1 / 32
    z = x[:, 3] - 1 / 1024 - (u + v) / 32
    ratio = np.maximum.reduce([u / float(a), v / float(a), z / g])
    assert abs(z.mean() - r5["empirical_mean_gamma_cond"]) < 1e-14
    assert abs(g - r5["exact_uncond_gamma_haar"]) < 1e-14
    assert max(ratio) <= 18 and r5["fraction_in_G_amp"] == 1
    out["haar"] = {
        "ME_m_p_N_maxerr_mean_z": res,
        "conditioned_gamma": float(z.mean()),
        "largest_ratio_vs_unconditioned_means": float(max(ratio)),
        "kept": len(x),
        "skipped": skip,
    }
    print("Haar and density checks", res, flush=True)


haar_checks()


def hybrid():
    q = ref["breakthrough1_hybrid_simulation"]
    draws, skip = random_states(5, 0.35, 20261217, 40)
    assert skip == q["rejected_marginal_draws"] == 0
    a, e = map(float, params(5, "0.35"))
    gap = np.min(draws[:, 3] - draws[:, 1:3].max(axis=1) / 32) / (e / 3)
    for key, v in [
        ("min_puregap_ratio_to_em_over_3", gap),
        ("e_over_a_sq", (e / a) ** 2),
        ("hybrid_lp_cost", 1 / a**2 + 3 / e**2),
        ("pure_node_cover_cost", 4 / a**2),
        ("pure_edge_cover_cost", 9 / e**2),
    ]:
        assert math.isclose(v, q[key], rel_tol=1e-12)
    rng = np.random.default_rng(987654321)

    def count(k):
        return math.ceil(36 * math.log(40 * 2**k) / e**2)

    confirmE = math.ceil(72 * math.log(40) / e**2)
    confirmV = math.ceil(512 * math.log(40) / a**2)
    short = 2 * count(1) + 2 * count(2)
    long = 6 * count(1) + 2 * count(2) + 2 * count(3)
    caps = [short + confirmE + confirmV, short + long + 2 * count(1) + confirmE]
    assert caps == [q["det_pairs_fixed_cap"], q["loc_pairs_fixed_cap"]]

    def trial(edge, r):
        probs = [1 / 1024] * 9
        mu = 1 / 32
        if edge >= 0:
            if edge < 6:
                mu = r[1]
                probs[:6] = [mu / 32] * 6
            probs[edge] = r[3]

        def toss(y, c):
            return rng.binomial(c, (1 + y) / 2)

        def duel(i, j, k):
            return j if toss(probs[i], count(k)) < toss(probs[j], count(k)) else i

        def confirm(mean, mu0, half, N):
            return 2 * toss(mean, N) >= N * (1 + mu0 + half)

        def three():
            return duel(duel(6, 7, 1), 8, 2)

        A = confirm(probs[three()], 1 / 1024, e / 6, confirmE)
        B = confirm(mu, 1 / 32, a / 16, confirmV)
        i = three()
        x, y, z = [duel(j, j + 1, 1) for j in (0, 2, 4)]
        win = duel(i, duel(duel(x, y, 2), z, 3), 1)
        chosen = win if confirm(probs[win], 1 / 1024, e / 6, confirmE) else -1
        return np.array([int((A or B) == (edge >= 0)), int(chosen == edge)])

    tally = np.zeros((3, 2), dtype=int)
    for _ in range(400):
        tally[0] += trial(-1, None)
    for r in draws:
        for _ in range(10):
            tally[1] += trial(0, r)
            tally[2] += trial(6, r)
    scores = (tally[0] + tally[1:]) / 800
    for i, typ in enumerate(["star", "matching"]):
        for j, task in enumerate(["det", "loc"]):
            assert scores[i, j] == q["balanced_success_" + task + "_" + typ + "_edge"]
    rng = np.random.default_rng(603701)
    # Opposite end of each bracket, fresh states and all possible edge labels.
    more, _ = random_states(5, 0.35, 19728, 24)
    full = np.array([sum(trial(i, r) for r in more for _ in range(4)) for i in range(-1, 9)])
    out["hybrid"] = {
        "caps": caps,
        "correct_of_400_null_star_match_det_loc": tally.tolist(),
        "minimum_gap_ratio": float(gap),
        "fresh_correct_of_96_null_then_all_edges_det_loc": full.tolist(),
    }
    print("Hybrid", out["hybrid"], flush=True)


hybrid()


def amplification():
    tab = ref["breakthrough2_markov_and_ratios"]
    # T_n and T'_n at -1, using T_n=2xT_{n-1}-T_{n-2}.
    a, b, u, v = 1, -1, 0, 1
    for j in range(1, 151):
        assert (-1) ** (j - 1) * v == j * j
        a, b, u, v = b, -2 * b - a, v, 2 * b - 2 * v - u
    assert tab["chebyshev_markov_sharpness_max_err_D1_to_10"] == 0
    rows = []
    ratios = []
    err = 0.0
    for m, pn in product((2, 5, 10, 20, 40), (0, 10, 20, 30, 50, 80, 95)):
        p = D(pn) / 100
        t = (1 - p) ** 2
        L = D(2) ** m
        d = L * L
        # Expand in non-identity weights to avoid cancellation near p=1.
        ex = lambda t: sum(math.comb(m, j) * t**j for j in range(1, m + 1))
        C = ex(3 * t)
        Q = ex(3 * t * t)
        ratio = (d - 1) * Q / C**2
        ratios.append(ratio)
        assert ratio == 1 if pn == 0 else ratio > 1
        if m == 2 or pn in (10, 30):
            continue
        lam = (1 - 8 * L / (d + 1)) / (
            18 * (2 * (C / (d + 1) / ex(t)).sqrt() + C / ((d + 1) * Q).sqrt()) ** 2
        )
        vals = [
            m,
            p,
            ratio,
            ratio.sqrt(),
            (2 * (1 + 3 * t * t).sqrt() / (1 + 3 * t)) ** m,
            ((d - 1) / (3 * m)).sqrt(),
            lam,
            lam.sqrt(),
        ]
        row = dict(
            zip(
                (
                    "m",
                    "p",
                    "R_mp_gamma_bell_over_mu_me",
                    "sqrt_R_mp",
                    "asymp_base_pow_m",
                    "p_to_1_limit_sqrt",
                    "Lambda_0",
                    "sqrt_Lambda_0",
                ),
                map(float, vals),
            )
        )
        q = tab["scaling_table"][len(rows)]
        compare(row, q)
        err = max([err] + [abs(1 - q[k] / v) for k, v in row.items() if v])
        rows.append(row)
    assert (
        len(rows) == len(tab["scaling_table"]) == 20
        and min(ratios) == tab["min_gamma_bell_over_mu_me_grid"]
    )
    t = D("1e-10")
    exact = ((1 + 3 * t * t) ** 5 - 1) / 1024
    direct = original["noise_params"](5, 0.99999)["gamma_bell"]
    assert exact > 0 and direct == 0
    out["markov"] = {
        "degrees": 150,
        "grid_count": len(ratios),
        "saved_rows_checked": len(rows),
        "max_relative_error": err,
        "gamma_bell_m5_p0.99999": [direct, str(exact)],
        "Lambda_0_definition": "lower proxy with beta replaced by 8L/(d+1)",
    }


amplification()


def continuous_check():
    # Exact coefficients of moments of average of n iid variables on {0,b,1}.
    # E W^i = b^(i-1)*u + (1-b^(i-1))*u^2 for i>=1.
    N = 0
    for x in sorted({F(j, k) for k in range(1, 19) for j in range(1, k + 1)}):
        n = int(1 / x)
        b = n * x
        assert F(1, 2) <= b <= 1
        moments = [[F(1)]] + [[] for _ in range(9)]
        for _ in range(n):
            new = []
            for j in range(10):
                v = [F(0)] * (j + 2)
                for i in range(j + 1):
                    f = [1] if i == 0 else [0, b ** (i - 1), 1 - b ** (i - 1)]
                    for a, w in enumerate(moments[j - i]):
                        for h, z in enumerate(f):
                            if w * z:
                                v[a + h] += math.comb(j, i) * w * z
                assert not any(v[j + 1 :])
                new.append(v[: j + 1])
            moments = new
        for j in range(1, 10):
            assert moments[j][1] / n**j == x ** (j - 1)
            N += 1
    out["continuous"] = {"rational_moment_checks": N}


continuous_check()


def flags():
    # ±Pauli states form a qubit design. Use Bloch vectors as integer labels.
    dirs = [tuple(s * int(i == j) for j in range(3)) for i in range(3) for s in (-1, 1)]
    dot = lambda i, j: sum(x * y for x, y in zip(i, j))
    # Here T=4, k=2, c=2. Check both orientations of a state of length 1/3.
    records = []
    for hist in product(dirs, repeat=4):
        a, b, c, d = hist
        prob = F(
            sum((1 - dot(a, u)) * (1 - dot(v, w)) for u, v, w in [(b, c, d), (c, b, d), (d, b, c)]),
            12,
        )
        assert 0 <= prob <= 1
        records.append((hist, prob))
    for r in [(0, 0, 0), (F(1, 3), 0, 0), (0, 0, F(1, 3)), (F(1, 9), F(2, 9), F(2, 9)), (0, 0, 1)]:
        avg = sum(
            prob * math.prod((1 + dot(r, i)) * F(1, 6) for i in hist) for hist, prob in records
        )
        assert avg == (1 - dot(r, r) * F(1, 9)) ** 2 / 4
    m, p = 5, F(4999, 5000)
    a, e = params(m, p)
    L = 2**m
    R = (L + 1) ** 2 * (1 - F(1, L))
    k = math.ceil(24 * R / a)
    cost = 11 * k * (e**2 + a**2)
    assert cost < F("1.4e-5")
    out["flags"] = {
        "histories": len(records),
        "states": 5,
        "m": m,
        "p": str(p),
        "a": str(a),
        "e": str(e),
        "k": k,
        "pair_cap": 11 * k,
        "K_times_a2_plus_e2": float(cost),
    }


flags()


def operator_and_design():
    # Build ordered swap averages directly, retaining the positive operator.
    L = 2
    T = 6
    dims = (L,) * T
    Id = np.eye(L**T)
    swaps = {}
    for i, j in combinations(range(T), 2):
        perm = np.arange(L**T).reshape(dims).swapaxes(i, j).flatten()
        swaps[i, j] = Id[perm]
    rho = np.array([[0.4, 0.15j], [-0.15j, 0.6]])
    state = rho
    for _ in range(T - 1):
        state = np.kron(state, rho)
    norms = []
    for k in (1, 2, 3):
        ops = []
        for pairs in combinations(list(swaps), k):
            if len({v for e in pairs for v in e}) != 2 * k:
                continue
            val = Id
            for pair in pairs:
                val = val @ (Id - swaps[pair])
            ops.append(val)
        avg = sum(ops) / len(ops)
        spec = np.linalg.eigvalsh(avg)
        bound = (1 - 1 / L + (L - 1 / L) / (T - 2 * k + 1)) ** k
        assert spec.min() > -1e-12 and spec.max() < bound + 1e-12
        assert abs(np.trace(state @ avg) - (1 - np.trace(rho @ rho)) ** k) < 1e-13
        norms.append([k, len(ops), float(spec.max()), bound])
    # Small-m finite phase design, without substituting a generic 2-design.
    L = 4
    mat = np.zeros((L**2, L**2), complex)
    for basis in np.eye(L):
        pr = np.outer(basis, basis)
        mat += np.kron(pr, pr) / (L * (L + 1))
    for phase in product([1.0, -1.0, 1j, -1j], repeat=L):
        pr = np.outer(phase, np.conjugate(phase)) / L
        mat += np.kron(pr, pr) * L / ((L + 1) * 4**L)
    flip = np.eye(L**2).reshape([L] * 4).swapaxes(0, 1).reshape(L**2, L**2)
    err = float(np.max(abs(mat - (np.eye(L**2) + flip) / (L * (L + 1)))))
    assert err < 1e-14
    a, e = params(5, F(9999, 10000))
    k = math.ceil(24 * F(33759, 32) / a)
    assert 11 * k == 60901232345925950 and 11 * k * (a * a + e * e) < F("1.28e-6")
    out["additional"] = {
        "qubit_six_slot_k_matchings_norm_bound": norms,
        "phase_design_L4_error": err,
        "m5_p0.9999_pair_cap": 11 * k,
        "m5_p0.9999_K_times_a2_plus_e2": float(11 * k * (a * a + e * e)),
    }


operator_and_design()


result_path("cover_audit").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
print(out["markov"], out["continuous"], out["flags"])
print("All checks passed.")
