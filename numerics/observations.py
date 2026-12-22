"""Independent deterministic audit. Python >=3.9, NumPy and SciPy. Run python numerics/observations.py."""

from _paths import result_path
import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
import json
from itertools import combinations, product, permutations
from math import comb, log, log2, sqrt, ceil, prod
from fractions import Fraction as F
import numpy as np
from scipy.stats import binom

rng = np.random.default_rng(1087983)


def bits(n):
    return (np.arange(2**n)[:, None] >> np.arange(n)) & 1


def power_sum(x, n):
    return sum(comb(n, k) * x**k for k in range(1, n + 1))


def sign_experiments():
    # Use distinct input/output variables in all four sign laws on K2.
    b = F(1, 32)
    q = [(1 + i * b) * (1 + j * b) / 4 for i, j in product((-1, 1), repeat=2)]

    def total(channel):
        out = list(zip(*channel))
        py = [sum(w * k for w, k in zip(q, col)) for col in out]
        return sum(
            sum(w * (k - r) ** 2 for w, k in zip(q, col)) / r for col, r in zip(out, py) if r
        )

    true = total(np.eye(4, dtype=int).tolist())
    rare = total([[1, 0], [0, 1], [0, 1], [0, 1]])
    assert true == 3 and rare == 1 and 1 / q[0] - 1 > 3
    # Explicit witnesses for all reported LP values, not an optimality claim.
    all_values = {}
    graphs = {
        "K2": (2, [(0, 1)]),
        "P3": (3, [(0, 1), (1, 2)]),
        "M2": (4, [(0, 1), (2, 3)]),
        "M3": (6, [(0, 1), (2, 3), (4, 5)]),
        "K1_3": (4, [(0, k) for k in range(1, 4)]),
        "K1_4": (5, [(0, k) for k in range(1, 5)]),
    }
    for n in (3, 4, 6):
        graphs["K" + str(n)] = (n, list(combinations(range(n), 2)))
    for name, (n, edges) in graphs.items():
        signs = 2 * bits(n) - 1
        w = ((1 + signs / 32) / 2).prod(1)
        z = (signs - 1 / 32) / sqrt(1 - 1 / 32**2)
        B = np.array([*z.T, *[z[:, i] * z[:, j] for i, j in edges]]).T
        assert np.allclose(B.T @ (w[:, None] * B), np.eye(B.shape[1]))
        degree = np.bincount(np.array(edges).flatten())
        funcs = [((signs[:, i] == -1) & (signs[:, j] == -1)) * 1.0 for i, j in edges]
        for i, j, k in combinations(range(n), 3):
            if all(e in edges for e in ((i, j), (i, k), (j, k))):
                # signs all agree. Choose a flipped triangle for mean close to 1/4
                # (use unflipped probability for the edge-only value below).
                for v in (1, -1):
                    funcs.append(
                        ((signs[:, i] * v == signs[:, j]) & (signs[:, i] * v == signs[:, k])) * 1.0
                    )
        vals = []
        for f in funcs:
            coef2 = ((w * f) @ B / (w @ f)) ** 2
            x = coef2[:n]
            y = coef2[n:].sum()
            vals.append((x.sum(), y, x.sum() + y, x @ degree / max(degree) + y))
        all_values[name] = np.max(vals, axis=0).round(6).tolist()
    # Direct partial traces of diagonal states, L=32 and delta=1/5, in integer units.
    base = np.full((32, 32, 32), 5, dtype=np.int64)
    Z = 1 - 2 * (np.arange(32) % 2)
    diff = {}
    for idx, add in [
        ("02", Z[:, None, None] * Z[None, None, :]),
        ("012", np.einsum("i,j,k->ijk", Z, Z, Z)),
    ]:
        a = base + add

        def pur(P, mask):
            v = P.sum(axis=tuple(i for i in range(3) if not (mask >> i) & 1))
            return F(int((v * v).sum()), int(P.sum()) ** 2)

        delta = [pur(a, j) - pur(base, j) for j in range(1, 8)]
        assert all(delta[j - 1] == 0 for j in [1, 2, 4, 3, 6])
        diff[idx] = [float(x) for x in delta]
    # Scalar hypercontractivity, evaluated exactly.
    scalar = {}
    for L, r in [(2, F(4)), (32, F(301, 100))]:
        disc = F(16, L * L - 1) - (2 * r - 6) * (r * r - F(L * L + 3, L * L - 1))
        assert disc < 0
        scalar[L] = dict(discriminant=float(disc), V_bound=float(r**4 - 1))
    c = F(3, 4) * F(1023, 1024) ** 2 / (648 * F(8109, 100))
    assert c > F(14, 10**6)
    return dict(
        K2_max=int(true),
        K2_minus_minus_indicator_channel=int(rare),
        per_outcome_ratio=float(1 / q[0] - 1),
        graph_witnesses=all_values,
        path_differences_by_mask=diff,
        scalar=scalar,
        converse_constant=float(c),
    )


def adaptive():
    # Exact binary tree, including zero likelihood branches and an overshoot.
    # (null plus probability, alternative plus probability) at each history.
    policy = [
        (F(1, 5), F(4, 5)),
        (F(1, 2), F(0)),
        (F(3, 5), F(1)),
        (F(1, 3), F(0)),
        (F(1, 2), F(1, 2)),
        (F(1, 4), F(1, 2)),
        (F(1, 2), F(0)),
    ]
    tv = I = second = first = tilt_tv = 0
    paths = [(0, F(1), F(1), F(1), None)]
    for depth in range(3):
        after = []
        for i, a, b, c, stop in paths:
            u, v = policy[i]
            I += a * (u - v) ** 2 / (u * (1 - u))
            qs = [u, 1 - u]
            ps = [v, 1 - v]
            row = [p if p >= q / 2 else q for p, q in zip(ps, qs)]
            for j in (0, 1):
                Q = a * qs[j]
                P = b * ps[j]
                M = stop if stop is not None else (P / Q if P >= 2 * Q else None)
                after.append((2 * i + 1 + j, Q, P, c * row[j] / sum(row), M))
        paths = after
    for _, q, p, c, M in paths:
        if M is None:
            M = p / q
        tv += max(q - p, 0)
        first += q * abs(1 - M)
        second += q * (1 - M) ** 2
        tilt_tv += max(q - c, 0)
    assert (
        tv <= first
        and first**2 <= second <= 4 * I
        and tv <= 4 * I + tilt_tv
        and 2 * tilt_tv**2 <= I
    )
    fixed = []
    for m in (5, 25, 100, 300):
        t = F(1, 2)
        d = 4**m
        # r=4, product of m Bell pairs on one edge, interrogate one specified edge.
        avgTV = (((1 + 3 * t * t) / 4) ** m - F(1, d)) / 8
        eta = power_sum(3 * t, 2 * m) / (d * (d + 1))
        fixed.append([m, float(avgTV / eta)])
    return dict(
        zero_alt_leaves=sum(p == 0 for _, _, p, _, _ in paths),
        TV=str(tv),
        I=str(I),
        stopped_abs=str(first),
        stopped_square=str(second),
        tilt_TV=str(tilt_tv),
        fixed_state_avg_TV_over_eta=fixed,
    )


def pure_cuts(vectors):
    # All marginal purities of a batch of pure states, one singular spectrum per bipartition.
    rows, d = vectors.shape
    n = d.bit_length() - 1
    answer = np.empty((rows, d))
    w = vectors.reshape((rows,) + (2,) * n)
    for mask in range(d // 2):
        axes = [j + 1 for j in range(n) if (mask >> j) & 1]
        other = [j for j in range(1, n + 1) if j not in axes]
        if len(axes) > len(other):
            axes, other = other, axes
        M = w.transpose([0] + axes + other).reshape(rows, 2 ** len(axes), -1)
        reduced = M @ M.swapaxes(1, 2).conj()
        answer[:, mask] = answer[:, d - 1 - mask] = np.sum(np.abs(reduced) ** 2, axis=(1, 2))
    return answer


def samples(m, count):
    x = rng.standard_normal((count, 4**m, 2)).view(np.complex128).reshape(count, -1)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def noisy(cuts, m, t):
    # Evaluate by contraction with weights, no Pauli matrices.
    f = np.array([(1 - t) / 2, t])
    w = f
    for j in range(1, m):
        w = np.outer(w, f).reshape(-1)
    T = cuts.reshape(len(cuts), 2**m, 2**m)
    return np.column_stack([T[:, 0, :] @ w, T[:, :, 0] @ w, w @ (T @ w).T])


def pure_and_haar():
    # Direct moments via permutation cycle counts on four replicas.
    def haar(m, s, t):
        globaldim = 4**m

        def moment(u):
            n = 2 * u
            total = 0
            for pi in permutations(range(n)):
                sites = 0
                for flips in product([0, 1], repeat=u):
                    perm = [v ^ flips[v // 2] for v in pi]
                    cycles = 0
                    seen = set()
                    for i in range(n):
                        if i in seen:
                            continue
                        cycles += 1
                        while i not in seen:
                            seen.add(i)
                            i = perm[i]
                    if not sum(flips):
                        spectators = 2**cycles
                    sites += 2**cycles * t ** sum(flips) * ((1 - t) / 2) ** (u - sum(flips))
                total += sites**s * spectators ** (2 * m - s)
            return total / prod(range(globaldim, globaldim + n))

        mu = moment(1)
        return mu - type(mu)(1) / (2**s), moment(2) - mu**2

    m = 2
    batch = pure_cuts(samples(m, 12000))
    x = noisy(batch, m, 9 / 16)
    mc = {}
    for j, s in [(0, 2), (2, 4)]:
        expected, var = haar(2, s, F(9, 16))
        w = x[:, j] - 2.0 ** (-s)
        assert abs(w.mean() - expected) < 6 * sqrt(var / len(w))
        assert abs(w.var() / var - 1) < 0.07
        mc[s] = dict(
            mean=float(w.mean()),
            target=float(expected),
            variance=float(w.var()),
            target_variance=float(var),
        )
    pw = 1 - sqrt((2 * sqrt(2) - 1) / 3)
    critical = {}
    for m in (5, 10, 20):
        L = 2**m
        # For stability, recompute standard deviations at high precision.
        from decimal import Decimal as D, localcontext

        with localcontext() as ctx:
            ctx.prec = 70
            values = [haar(m, s, (D(8).sqrt() - 1) / 3) for s in (m, 2 * m)]
            diff = values[1][0] + D(1) / L**2 - values[0][0] - D(1) / L
            assert abs(diff - (1 - D(L).sqrt()) / (L**2 + 1)) < D("1e-50")
            critical[m] = [float(diff), *[float(v[1].sqrt() * L**2) for v in values]]
    assert haar(5, 10, F(1))[1] == 0
    checks = 0
    for m in (1, 2, 3, 4, 5):
        d = 4**m
        L = 2**m
        states = np.vstack((samples(m, 12), np.eye(1, d), np.eye(L).reshape(1, -1) / sqrt(L)))
        cuts = pure_cuts(states)
        for t in (0.0, 0.04, 0.23, 1 / 3, 0.5, 0.75, 0.9, 1.0):
            a, b, e = noisy(cuts, m, t).T
            h = 1 + 3 * t
            c = (h / 4) ** m
            assert min(e - c * np.maximum(a, b)) >= -1.0e-11
            assert min(e) >= c * c - 1.0e-11
            if h >= 2:
                rho = 4 * t / h
                expectation = sum(
                    comb(m, j) * rho**j * (1 - rho) ** (m - j) * max(0, 1 - 2.0 ** (m - 2 * j))
                    for j in range(m + 1)
                )
                assert expectation >= 1 / 3 - 1.0e-12
                assert min(e - np.maximum(a, b) / L) >= c * c * expectation - 1.0e-11
            checks += len(states)
    return dict(
        monte_carlo_m2_p025=mc,
        critical_difference_and_scaled_sd=critical,
        sd_node_exponent=3 - 0.5 * log2(1 + 3 * (1 - pw) ** 4),
        pure_trials=checks,
        p_w=pw,
        p_c=1 - sqrt((2**1.75 - 1) / 3),
        p_bell=1 - 3 ** (-0.25),
        p_weighted=1 - ((sqrt(8) - 1) / 3) ** 0.25,
    )


def weighted():
    # Build noisy diagonal distributions by the classical BSC channel,
    # then get all parity moments from collision probabilities.
    m, n = 2, 4
    L, d = 4, 16
    p = F(1, 5)
    t = (1 - p) ** 2
    z = bits(n)
    chars = 1 - 2 * ((z @ z.T) % 2)
    a = 1 - 2 * z[:, 0]
    b = 1 - 2 * z[:, 1]
    dists = [(1 + 0.8 * a) / d, (1 + a * b) / d]
    kernel = np.array([[0.9, 0.1], [0.1, 0.9]])
    noise = np.array([[1.0]])
    for _ in range(n):
        noise = np.kron(noise, kernel)
    ys = np.prod((1 - float(t)) / 2 + float(t) * (1 - 2 * z), axis=1)

    def prob(P):
        r = []
        for mask in range(d):
            marginal = np.bincount(np.arange(d) & mask, weights=P, minlength=d)
            r.append(marginal @ marginal)
        swap_probs = chars @ r / d
        assert min(swap_probs) > -1.0e-14
        return [r[3], r[12], r[15], swap_probs @ ys]

    controls = [prob(noise @ v) for v in dists]
    assert np.allclose(controls[0][:3], controls[1][:3]) and controls[0][-1] > controls[1][-1]

    # Build A from a depolarisation superoperator on each half of a swap.
    def local_D(A):
        return (1 - float(p)) * A + float(p) * np.trace(A) / 2 * np.eye(2)

    A = np.zeros((4, 4))
    for j, k in product(range(2), repeat=2):
        X = np.outer(np.eye(2)[j], np.eye(2)[k])
        A += np.kron(local_D(X), local_D(X.T))
    tr = [float(np.trace(np.linalg.matrix_power(A, k))) ** n for k in (1, 2, 3)]
    y0, y02 = [v / d**2 for v in tr[:2]]
    y1, y12 = [v / (d * (d + 1)) for v in [tr[0] + tr[1], tr[1] + tr[2]]]
    assert abs(y02 - ((1 + 3 * t * t) / 4) ** n) < 1.0e-14
    # Compare sign chi-square with the exact sum of centred product moments.
    cuts = pure_cuts(samples(2, 2000))
    observed = np.zeros_like(cuts)
    for mask in range(d):
        for sub in range(d):
            if (mask & sub) == sub:
                k = bin(mask).count("1")
                j = bin(sub).count("1")
                observed[:, mask] += float(t**j * ((1 - t) / 2) ** (k - j)) * cuts[:, sub]
    q = (0.75 - 0.5 * z).prod(1)
    law = observed @ chars / d
    assert np.min(law) > -1.0e-11 and np.allclose(law.sum(1), 1)
    assert np.allclose(law @ ys, noisy(cuts, m, float(t * t))[:, 2])
    chi = ((law - q) ** 2 / q).sum(1)
    assert chi.mean() < 3 * (y02 - 1 / d**2)
    return dict(
        control_purities_then_means=controls,
        null=[y0, y02],
        alt=[y1, y12],
        max_abs=float(np.max(abs(ys))),
        chi_mc=float(chi.mean()),
        chi_upper=3 * (y02 - 1 / d**2),
        bases=[
            [p1, 16 / (1 + 3 * (1 - p1) ** 2) ** 2, 4 / (1 + 3 * (1 - p1) ** 4)]
            for p1 in [0.1, 0.2]
        ],
    )


def matches(n):
    # S_j=ceil(n/2^(j-1)); m_j=S_j-S_{j+1}.
    return [((n - 1) >> (j - 1)) - ((n - 1) >> j) for j in range(1, (n - 1).bit_length() + 1)]


def brackets():
    factors = []
    for n in range(2, 201):
        ms = matches(n)
        assert sum(ms) == n - 1
        assert all(2**j * v <= 2 * (n - 1) for j, v in enumerate(ms, 1))
        factors.append(sum(j * v for j, v in enumerate(ms, 1)) / (n - 1))
    L = 32
    d = L * L
    t = 0.81
    h = 1 + 3 * t
    eta = (h**10 - 1) / d / (d + 1)
    node = (h**5 - 1) / L / (d + 1)
    proxy_purity = 1 / d + 0.75 * eta
    pure_lower = (h / 4) ** 10
    assert proxy_purity < pure_lower
    threshold = 1 / d + 3 * eta / 8
    confirm = ceil(log(10) * 128 / (9 * eta**2))
    min_hits = ceil((1 + threshold) * confirm / 2)
    null = binom.cdf(min_hits - 1, confirm, (1 + 1 / d) / 2)
    # Exact probabilities for a fixed ordering, by merging the distributions
    # of each bracket's possible winners. All ties go to the left contestant.
    from functools import lru_cache

    @lru_cache(None)
    def win(n, p, q):
        k = np.arange(n + 1)
        return float(binom.pmf(k, n, p) @ binom.cdf(k, n, q))

    def solve(edges, incident, planted):
        n = len(edges)
        ns = [ceil(4 * log(10 * 2**r) / (0.625 * eta) ** 2) for r in range(1, len(matches(n)) + 1)]
        cost = confirm + 2 * sum(u * v for u, v in zip(ns, matches(n)))
        alt = []
        for target in edges:
            probs = [(1 + 1 / d + x) / 2 for x in (0.0, incident, planted)]
            # Each distribution has three types: spectator, incident, planted.
            groups = [
                np.eye(3)[2 if e == target else int(bool(set(target) & set(e)))] for e in edges
            ]
            for k in ns:
                W = np.array([[win(k, x, y) for y in probs] for x in probs])
                after = []
                for l, r in zip(groups[::2], groups[1::2]):
                    joint = np.outer(l, r)
                    after.append((joint * W).sum(1) + (joint * (1 - W)).sum(0))
                if len(groups) % 2:
                    after.append(groups[-1])
                groups = after
            assert np.isclose(sum(groups[0]), 1.0)
            alt.append(groups[0][2] * binom.sf(min_hits - 1, confirm, probs[2]))
        return dict(
            total=cost,
            ratio=cost * eta**2 / n,
            alt=float(np.mean(alt)),
            balanced=float((null + np.mean(alt)) / 2),
        )

    graphs = dict(
        P3=[(0, 1), (1, 2)],
        M8=[(i, i + 8) for i in range(8)],
        K1_8=[(i, 8) for i in range(8)],
        K6=list(combinations(range(6), 2)),
    )
    out = {}
    for name, G in graphs.items():
        out[name] = dict(
            supplied_proxy=solve(G, 2 * node / L, 0.75 * eta),
            boundary_proxy=solve(G, eta / 8, 0.75 * eta),
        )
    # For comparison, fresh pure states and actual conditional sign probabilities.
    cuts = pure_cuts(samples(5, 48))
    accepted = cuts[cuts[:, L - 1] <= 0.25]
    values = noisy(accepted, 5, t)
    assert len(accepted) > 0
    assert min(values[:, 2] - np.maximum(values[:, 0], values[:, 1]) / L) >= eta / 3
    # On a star the first endpoint is the centre. All competitors have that marginal.
    star = np.array(
        [solve(graphs["K1_8"], (a - 1 / L) / L, e - 1 / d)["balanced"] for a, b, e in values]
    )
    return dict(
        max_factor=max(factors),
        n_fin=confirm,
        null_success=float(null),
        proxy_purity=proxy_purity,
        all_pure_lower=pure_lower,
        supplied_incident_shift_in_eta_units=2 * node / (L * eta),
        models=out,
        conditioned_star_states=len(star),
        conditioned_star_balanced=float(star.mean()),
        conditional_state_standard_error=float(star.std(ddof=1) / sqrt(len(star))),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    functions = (sign_experiments, adaptive, pure_and_haar, weighted, brackets)
    results = {func.__name__: func() for func in functions}
    result_path("observations").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("All checks passed.")
