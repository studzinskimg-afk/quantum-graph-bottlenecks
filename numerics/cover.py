#!/usr/bin/env python3
"""Graph cover, hybrid detection, and the final-decision checks.
The first group of output keys describes the graph LP and the second
describes decision-only sufficiency. Historical JSON keys are preserved.
"""

from __future__ import annotations

from _paths import result_path
import json
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Noise and purity parameters in the graph model
# ---------------------------------------------------------------------------


def noise_params(m: int, p: float) -> Dict[str, float]:
    L = 2**m
    d = L**2
    t = (1.0 - p) ** 2
    h = 1.0 + 3.0 * t
    a_m = (h**m - 1.0) / (L * (d + 1.0))
    e_m = (h ** (2 * m) - 1.0) / (d * (d + 1.0))
    eta_star = max(a_m, e_m)
    alpha_prod = ((1.0 + t) ** m - 1.0) / L
    gamma_bell = ((1.0 + 3.0 * t**2) ** m - 1.0) / d
    gamma_haar = (h**m - 1.0) ** 2 / (d * (d + 1.0))
    mu_me = (h**m - 1.0) ** 2 / (d * (d - 1.0))
    return {
        "m": m,
        "p": p,
        "L": L,
        "d": d,
        "t": t,
        "h": h,
        "a_m": a_m,
        "e_m": e_m,
        "eta_star": eta_star,
        "alpha_prod": alpha_prod,
        "gamma_bell": gamma_bell,
        "gamma_haar": gamma_haar,
        "mu_me": mu_me,
    }


# ---------------------------------------------------------------------------
# Graph families and fractional cover solver
# ---------------------------------------------------------------------------


def make_graphs() -> List[Tuple[str, int, List[Tuple[int, int]], bool, str]]:
    """Return list of (name, num_vertices, edges, is_bipartite, family)."""
    graphs = []

    # 1. Complete graphs K_5, K_6
    for n in (5, 6):
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        graphs.append((f"K_{n}", n, edges, False, "regular"))

    # 2. Odd cycle C_5 (half-integral witness) and even cycle C_6 (bipartite)
    graphs.append(("C_5", 5, [(i, (i + 1) % 5) for i in range(5)], False, "regular"))
    graphs.append(("C_6", 6, [(i, (i + 1) % 6) for i in range(6)], True, "regular"))

    # 3. Petersen graph (3-regular, N=10, B=15, non-bipartite)
    petersen_edges = (
        [(i, (i + 1) % 5) for i in range(5)]
        + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
        + [(i, 5 + i) for i in range(5)]
    )
    graphs.append(("Petersen", 10, petersen_edges, False, "regular"))

    # 4. Star K_{1,8} and complete bipartite K_{3,8} (edge-transitive non-star)
    graphs.append(("K_1_8", 9, [(0, j) for j in range(1, 9)], True, "star"))
    k38 = [(i, 3 + j) for i in range(3) for j in range(8)]
    graphs.append(("K_3_8", 11, k38, True, "complete_bipartite"))

    # 5. Disjoint unions K_{1,r} U M_s (hybrid vertex-edge cover witnesses)
    for r, s in [(6, 3), (8, 4), (10, 10)]:
        edges = [(0, j) for j in range(1, r + 1)]
        base = r + 1
        for k in range(s):
            edges.append((base + 2 * k, base + 2 * k + 1))
        graphs.append((f"K_1_{r}_U_M_{s}", base + 2 * s, edges, True, "star_plus_matching"))

    # 6. Connected broom graph B_{8,6}: star K_{1,8} with path of 6 edges attached to center
    broom_edges = [(0, j) for j in range(1, 9)] + [(0, 9)] + [(9 + k, 10 + k) for k in range(5)]
    graphs.append(("Broom_8_6", 15, broom_edges, True, "irregular_tree"))

    # 7. Lollipop K_5 + P_5 (non-bipartite irregular)
    lolli_edges = [(i, j) for i in range(5) for j in range(i + 1, 5)] + [
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
    ]
    graphs.append(("Lollipop_K5_P5", 10, lolli_edges, False, "irregular"))

    # 8. Double star S_{4,6}
    dstar_edges = [(0, 1)] + [(0, 2 + i) for i in range(4)] + [(1, 6 + j) for j in range(6)]
    graphs.append(("DoubleStar_4_6", 12, dstar_edges, True, "irregular_tree"))

    # 9. Three deterministic Erdos-Renyi random graphs G(12, 0.35)
    for seed in (101, 202, 303):
        rng = np.random.default_rng(seed)
        edges = []
        for i in range(12):
            for j in range(i + 1, 12):
                if rng.random() < 0.35:
                    edges.append((i, j))
        graphs.append((f"ER_12_seed{seed}", 12, edges, False, "random"))

    return graphs


def solve_fractional_cover_lp(
    n_verts: int, edges: List[Tuple[int, int]], a_m: float, e_m: float
) -> Dict[str, object]:
    """Solve primal and dual of lambda*(G; a_m, e_m) using HiGHS simplex."""
    B = len(edges)
    # Normalize objective by multiplying by min(a_m^2, e_m^2) for numerical conditioning
    scale = min(a_m**2, e_m**2)
    c_v = scale / (a_m**2)
    c_e = scale / (e_m**2)

    # Primal: min c_v sum x_v + c_e sum y_e  s.t. -(x_u + x_v + y_e) <= -1, x,y >= 0
    c_primal = np.concatenate([np.full(n_verts, c_v), np.full(B, c_e)])
    A_ub = np.zeros((B, n_verts + B), dtype=float)
    for idx, (u, v) in enumerate(edges):
        A_ub[idx, u] = -1.0
        A_ub[idx, v] = -1.0
        A_ub[idx, n_verts + idx] = -1.0
    b_ub = -np.ones(B, dtype=float)
    res_p = linprog(c_primal, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs-ds")
    assert res_p.success, f"Primal LP failed: {res_p.message}"

    x_star = res_p.x[:n_verts]
    y_star = res_p.x[n_verts:]
    lam_primal = float(res_p.fun / scale)

    # Dual: max sum w_e  s.t. sum_{e ni v} w_e <= c_v, 0 <= w_e <= c_e
    A_dual = np.zeros((n_verts, B), dtype=float)
    for idx, (u, v) in enumerate(edges):
        A_dual[u, idx] = 1.0
        A_dual[v, idx] = 1.0
    res_d = linprog(
        -np.ones(B, dtype=float),
        A_ub=A_dual,
        b_ub=np.full(n_verts, c_v),
        bounds=(0.0, c_e),
        method="highs-ds",
    )
    assert res_d.success, f"Dual LP failed: {res_d.message}"
    lam_dual = float(-res_d.fun / scale)

    # Check half-integrality and integrality
    def dist_to_set(arr: np.ndarray, allowed: Tuple[float, ...]) -> float:
        return float(np.max([min(abs(val - a) for a in allowed) for val in arr]))

    max_half_err = max(dist_to_set(x_star, (0.0, 0.5, 1.0)), dist_to_set(y_star, (0.0, 0.5, 1.0)))
    max_int_err = max(dist_to_set(x_star, (0.0, 1.0)), dist_to_set(y_star, (0.0, 1.0)))

    # Half-integral rounding: V_0 = {v : x_v >= 0.5 - tol}, E_0 = {e : y_e >= 1 - tol}
    tol = 1e-7
    V0 = [v for v in range(n_verts) if x_star[v] >= 0.5 - tol]
    V0_set = set(V0)
    E0 = [idx for idx in range(B) if y_star[idx] >= 1.0 - tol]
    E0_set = set(E0)

    # Verify every edge is covered
    uncovered = [
        idx
        for idx, (u, v) in enumerate(edges)
        if (u not in V0_set and v not in V0_set and idx not in E0_set)
    ]
    assert len(uncovered) == 0, f"Uncovered edges: {uncovered}"

    rounded_cost = len(V0) / (a_m**2) + len(E0) / (e_m**2)
    rounding_ratio = rounded_cost / lam_primal

    # Compare against Theorem 5 eq:graphcost denominator B / (e_m^2 + Delta a_m^2)
    deg = [0] * n_verts
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    Delta = max(deg)
    N_noniso = sum(1 for d in deg if d > 0)
    old_lb = B / (e_m**2 + Delta * a_m**2)

    return {
        "N_noniso": N_noniso,
        "B": B,
        "Delta": Delta,
        "lambda_primal": lam_primal,
        "lambda_dual": lam_dual,
        "duality_rel_err": abs(lam_primal - lam_dual) / lam_primal,
        "max_half_int_err": max_half_err,
        "max_int_err": max_int_err,
        "V0_size": len(V0),
        "E0_size": len(E0),
        "rounding_ratio": rounding_ratio,
        "old_graphcost_ratio": lam_primal / old_lb,
    }


def check_cover_lp() -> Dict[str, object]:
    m = 5
    p_grid = [
        ("p=0.00 (h=4.0)", 0.0),
        ("p=0.15 (h=3.1675)", 0.15),
        ("p=0.35 (h=2.2675)", 0.35),
        ("p=boundary (h=2.0)", 1.0 - 1.0 / math.sqrt(3.0)),
        ("p=0.60 (h=1.48)", 0.60),
    ]
    graphs = make_graphs()
    records = []
    max_half_err_all = 0.0
    max_int_err_bipartite = 0.0
    max_duality_err = 0.0
    max_rounding_ratio = 0.0
    max_rounding_ratio_bipartite = 0.0
    closed_form_max_rel_err = 0.0

    for gname, n_verts, edges, is_bip, family in graphs:
        for plabel, p in p_grid:
            npars = noise_params(m, p)
            a_m, e_m, eta_star = npars["a_m"], npars["e_m"], npars["eta_star"]
            res = solve_fractional_cover_lp(n_verts, edges, a_m, e_m)
            max_half_err_all = max(max_half_err_all, res["max_half_int_err"])
            max_duality_err = max(max_duality_err, res["duality_rel_err"])
            max_rounding_ratio = max(max_rounding_ratio, res["rounding_ratio"])
            if is_bip:
                max_int_err_bipartite = max(max_int_err_bipartite, res["max_int_err"])
                max_rounding_ratio_bipartite = max(
                    max_rounding_ratio_bipartite, res["rounding_ratio"]
                )

            # Verify exact closed forms where applicable
            cf = None
            if family == "regular":
                cf = min(res["N_noniso"] / (2.0 * a_m**2), res["B"] / (e_m**2))
            elif gname == "K_1_8":
                cf = min(1.0 / (a_m**2), 8.0 / (e_m**2))
            elif gname == "K_3_8":
                cf = min(3.0 / (a_m**2), 24.0 / (e_m**2))
            elif family == "star_plus_matching":
                parts = gname.split("_")
                r_val, s_val = int(parts[2]), int(parts[5])
                cf = min(1.0 / (a_m**2), r_val / (e_m**2)) + s_val / (eta_star**2)

            if cf is not None:
                rel = abs(res["lambda_primal"] - cf) / cf
                closed_form_max_rel_err = max(closed_form_max_rel_err, rel)
                assert rel < 1e-10, f"Closed form mismatch on {gname} {plabel}: {rel}"

            assert res["max_half_int_err"] < 1e-9, f"Half-integrality violated on {gname} {plabel}"
            if is_bip:
                assert res["max_int_err"] < 1e-9, (
                    f"Bipartite integrality violated on {gname} {plabel}"
                )
            assert res["rounding_ratio"] <= 2.0 + 1e-9

            if gname in (
                "C_5",
                "K_5",
                "K_3_8",
                "K_1_6_U_M_3",
                "K_1_10_U_M_10",
                "Broom_8_6",
                "Petersen",
            ):
                records.append(
                    {
                        "graph": gname,
                        "p_label": plabel,
                        "p": round(p, 6),
                        "h": round(npars["h"], 6),
                        "V0_size": res["V0_size"],
                        "E0_size": res["E0_size"],
                        "lambda_star": res["lambda_primal"],
                        "rounding_ratio": round(res["rounding_ratio"], 6),
                        "improvement_over_eq_graphcost": round(res["old_graphcost_ratio"], 6),
                    }
                )

    return {
        "num_instances_tested": len(graphs) * len(p_grid),
        "max_half_integrality_err": max_half_err_all,
        "max_bipartite_integrality_err": max_int_err_bipartite,
        "max_duality_rel_err": max_duality_err,
        "max_rounding_ratio_all": max_rounding_ratio,
        "max_rounding_ratio_bipartite": max_rounding_ratio_bipartite,
        "closed_form_max_rel_err": closed_form_max_rel_err,
        "highlighted_instances": records,
    }


def check_cover_constants() -> Dict[str, float]:
    """Verify exact analytical universal constants and error budgets at m=5."""
    m = 5
    L = 2**m
    d = L**2
    beta_upper = 8.0 * L / (L**2 + 1.0)
    sigma2 = 1.0 - 1.0 / (L**2)
    gamma_null = 3.01
    c_det = (1.0 - beta_upper) * (sigma2**2) / (648.0 * (gamma_null**4 - 1.0))
    c_loc_simple = (1.0 - beta_upper) * sigma2 * 512.0 / (144.0 * 4.0 * 544.0 * 3.0 * 1025.0)
    # Using eq:relative: E[X_s^2] = eta_s^2 + Var(C_s) <= (1 + 2/(3m) + 2/d) * eta_s^2
    rel_x2_factor = 1.0 + 2.0 / (3.0 * m) + 2.0 / d
    c_loc_rel = (1.0 - beta_upper) * sigma2 * 512.0 / (144.0 * 4.0 * 544.0 * rel_x2_factor * 1025.0)

    xi = (128.0 / (49.0 * (1.0 - beta_upper))) * (2.0 / (3.0 * m) + 2.0 / d)
    delta = 1.0 / 40.0
    err_h_le_2_det = 0.5 * xi + 1.5 * delta
    err_h_le_2_loc = 0.5 * xi + 2.0 * delta
    err_h_ge_2_det = 0.5 * xi + 2.0 * delta
    err_h_ge_2_loc = 0.5 * xi + 2.25 * delta

    assert c_det > 1.4e-5
    assert c_loc_simple > 3.9e-7
    assert c_loc_rel > 1.0e-6
    assert max(err_h_le_2_det, err_h_le_2_loc, err_h_ge_2_det, err_h_ge_2_loc) < 1.0 / 3.0

    return {
        "m": m,
        "beta_upper": beta_upper,
        "sigma2": sigma2,
        "c_det_exact": c_det,
        "c_loc_exact_3eta2": c_loc_simple,
        "c_loc_exact_relative": c_loc_rel,
        "xi_upper": xi,
        "delta": delta,
        "balanced_err_h_le_2_det": err_h_le_2_det,
        "balanced_err_h_le_2_loc": err_h_le_2_loc,
        "balanced_err_h_ge_2_det": err_h_ge_2_det,
        "balanced_err_h_ge_2_loc": err_h_ge_2_loc,
    }


# ---------------------------------------------------------------------------
# Conditioned complex Haar simulation on K_{1,6} U M_3
# ---------------------------------------------------------------------------


def exact_noisy_purities_two_block(
    psi: np.ndarray, m: int, p: float
) -> Tuple[float, float, float, float]:
    """Compute exact clean marginal purity c_u and noisy purities (C_u, C_v, C_uv)
    for a pure state psi on 2m qubits using the subset-purity formula:
      C_S = sum_{A subset S} t^{|A|} ((1-t)/2)^{|S|-|A|} c_A.
    """
    L = 2**m
    t = (1.0 - p) ** 2
    a = (1.0 - t) / 2.0
    # Reshape psi into 2m binary axes of size 2
    tensor = psi.reshape((2,) * (2 * m))

    # Clean marginal purity c_u (first m qubits)
    mat_uv = psi.reshape(L, L)
    rho_u = mat_uv @ mat_uv.conj().T
    c_u_clean = float(np.real(np.trace(rho_u @ rho_u)))

    # Subset purities on U (2^m subsets) and V (2^m subsets)
    c_U_sub = np.empty(L, dtype=float)
    c_V_sub = np.empty(L, dtype=float)
    w_m = np.empty(L, dtype=float)
    for mask in range(L):
        bits = [k for k in range(m) if (mask >> k) & 1]
        kcnt = len(bits)
        w_m[mask] = (t**kcnt) * (a ** (m - kcnt))
        if kcnt == 0:
            c_U_sub[mask] = 1.0
            c_V_sub[mask] = 1.0
        else:
            # Purity of subset bits in U
            rest_u = [j for j in range(2 * m) if j not in bits]
            mat = np.transpose(tensor, bits + rest_u).reshape(2**kcnt, -1)
            gram = mat @ mat.conj().T
            c_U_sub[mask] = float(np.real(np.sum(np.abs(gram) ** 2)))

            bits_v = [m + k for k in bits]
            rest_v = [j for j in range(2 * m) if j not in bits_v]
            mat_v = np.transpose(tensor, bits_v + rest_v).reshape(2**kcnt, -1)
            gram_v = mat_v @ mat_v.conj().T
            c_V_sub[mask] = float(np.real(np.sum(np.abs(gram_v) ** 2)))

    C_u = float(np.dot(w_m, c_U_sub))
    C_v = float(np.dot(w_m, c_V_sub))

    # For C_uv on 2m qubits: use purity symmetry c_A = c_{A^c} for pure states!
    # At m=5, 2^{2m} = 1024 subsets; compute directly for |A| <= m (512 subsets + complement).
    C_uv = 0.0
    total_bits = 2 * m
    for mask in range(1 << (total_bits - 1)):
        # Pair mask and its complement (which have identical clean purity!)
        comp = ((1 << total_bits) - 1) ^ mask
        bits = [k for k in range(total_bits) if (mask >> k) & 1]
        kcnt = len(bits)
        if kcnt == 0:
            c_val = 1.0
        else:
            # Choose smaller side for faster Gram matrix
            if kcnt <= m:
                keep = bits
                rest = [j for j in range(total_bits) if j not in keep]
            else:
                keep = [j for j in range(total_bits) if j not in bits]
                rest = bits
            mat = np.transpose(tensor, keep + rest).reshape(1 << len(keep), -1)
            gram = mat @ mat.conj().T
            c_val = float(np.real(np.sum(np.abs(gram) ** 2)))
        w1 = (t**kcnt) * (a ** (total_bits - kcnt))
        w2 = (t ** (total_bits - kcnt)) * (a**kcnt)
        C_uv += (w1 + w2) * c_val

    return c_u_clean, C_u, C_v, float(C_uv)


def run_knockout_tournament(
    rng: np.random.Generator,
    contestants: List[int],
    means: Dict[int, float],
    g: float,
    delta: float,
) -> Tuple[int, int]:
    """Run the knockout tournament from Supplementary Note 10 using binomial swap counts.
    Each swap sign s in {+1, -1} has Pr(s=+1) = (1 + mu)/2.
    Returns (winner, total_pairs_used).
    """
    survivors = list(contestants)
    total_pairs = 0
    rnd = 1
    while len(survivors) > 1:
        n_j = math.ceil(4.0 * (g**-2) * math.log((2**rnd) / delta))
        next_surv = []
        idx = 0
        while idx + 1 < len(survivors):
            a_id, b_id = survivors[idx], survivors[idx + 1]
            pa = 0.5 * (1.0 + means[a_id])
            pb = 0.5 * (1.0 + means[b_id])
            # Empirical mean of signs = (2*k - n_j)/n_j; comparing means == comparing k
            ka = int(rng.binomial(n_j, pa))
            kb = int(rng.binomial(n_j, pb))
            total_pairs += 2 * n_j
            next_surv.append(a_id if ka >= kb else b_id)
            idx += 2
        if idx < len(survivors):
            next_surv.append(survivors[idx])
        survivors = next_surv
        rnd += 1
    return survivors[0], total_pairs


def confirm_contestant(
    rng: np.random.Generator, mean_val: float, mu0: float, g: float, delta: float
) -> Tuple[bool, int]:
    n_conf = math.ceil(8.0 * (g**-2) * math.log(1.0 / delta))
    prob_plus = 0.5 * (1.0 + mean_val)
    k_plus = int(rng.binomial(n_conf, prob_plus))
    emp_mean = (2.0 * k_plus - n_conf) / n_conf
    return (emp_mean >= mu0 + 0.5 * g), n_conf


def check_hybrid_simulation() -> Dict[str, object]:
    """Simulate conditioned complex Haar plants (m=5, p=0.35, h=2.2675 > 2) on the
    hybrid irregular graph G = K_{1,6} U M_3, where LP strictly hybridizes
    (V0 = {center}, E0 = {3 matching edges}).
    """
    m = 5
    p = 0.35
    npars = noise_params(m, p)
    L, d = npars["L"], npars["d"]
    a_m, e_m = npars["a_m"], npars["e_m"]
    delta = 1.0 / 40.0
    g_v = a_m / 8.0
    g_e = e_m / 3.0

    # Graph K_{1,6} U M_3:
    # Vertices: 0 (star center), 1..6 (star leaves), 7..12 (3 matching edges)
    star_edges = [(0, j) for j in range(1, 7)]
    match_edges = [(7, 8), (9, 10), (11, 12)]
    all_edges = star_edges + match_edges
    # Optimal half-integral cover at p=0.35: V0 = [0], E0 = [6, 7, 8] (indices of match_edges)
    # Check LP explicitly
    lp_info = solve_fractional_cover_lp(13, all_edges, a_m, e_m)
    assert lp_info["V0_size"] == 1 and lp_info["E0_size"] == 3, (
        f"Expected hybrid V0=1,E0=3, got {lp_info}"
    )

    # Draw 40 actual conditioned Haar pure states on 2m=10 qubits (d=1024)
    rng_state = np.random.default_rng(20261217)
    n_draws = 40
    haar_purities = []
    rejected = 0
    while len(haar_purities) < n_draws:
        z = rng_state.normal(size=d) + 1j * rng_state.normal(size=d)
        psi = z / np.linalg.norm(z)
        c_u_clean, C_u, C_v, C_uv = exact_noisy_purities_two_block(psi, m, p)
        if c_u_clean <= 0.25:
            haar_purities.append((c_u_clean, C_u, C_v, C_uv))
        else:
            rejected += 1

    # Verify eq:puregap holds on every single draw
    min_puregap_ratio = min(
        min(C_uv - C_u / L, C_uv - C_v / L) / (e_m / 3.0) for _, C_u, C_v, C_uv in haar_purities
    )
    assert min_puregap_ratio >= 1.0, f"Puregap failed: {min_puregap_ratio}"

    # Run 10 protocol trials per Haar draw (400 trials each for null, star edge 0, matching edge 6)
    rng_sim = np.random.default_rng(987654321)
    trials_per_draw = 10
    n_null_trials = n_draws * trials_per_draw

    def run_hybrid_loc_and_det(planted_edge_idx: int | None, C_u: float, C_v: float, C_uv: float):
        # Node means & edge means
        node_means = {v: 1.0 / L for v in range(13)}
        edge_means = {idx: 1.0 / d for idx in range(len(all_edges))}
        if planted_edge_idx is not None:
            pu, pv = all_edges[planted_edge_idx]
            node_means[pu] = C_u
            node_means[pv] = C_v
            for idx, (u, v) in enumerate(all_edges):
                if idx == planted_edge_idx:
                    edge_means[idx] = C_uv
                elif u == pu or v == pu:
                    edge_means[idx] = C_u / L
                elif u == pv or v == pv:
                    edge_means[idx] = C_v / L

        # --- Hybrid Detection ---
        # Branch A: edge knockout on E0 = [6,7,8] + confirmation
        eA, pairs_A = run_knockout_tournament(rng_sim, [6, 7, 8], edge_means, g_e, delta)
        pass_A, pairs_cA = confirm_contestant(rng_sim, edge_means[eA], 1.0 / d, g_e, delta)
        # Branch B: node knockout on V0 = [0] (size 1 => 0 selection pairs) + confirmation
        pass_B, pairs_cB = confirm_contestant(rng_sim, node_means[0], 1.0 / L, g_v, delta)
        det_alt = pass_A or pass_B
        det_pairs = pairs_A + pairs_cA + pairs_cB

        # --- Hybrid Location ---
        # Branch A: edge knockout on E0 = [6,7,8] -> eA_loc
        eA_loc, pA = run_knockout_tournament(rng_sim, [6, 7, 8], edge_means, g_e, delta)
        # Branch B: V0=[0] -> uB=0, then edge knockout on delta(0) = [0..5] -> eB_loc
        eB_loc, pB = run_knockout_tournament(rng_sim, [0, 1, 2, 3, 4, 5], edge_means, g_e, delta)
        # Duel between eA_loc and eB_loc (gap g_e, delta/2)
        n_duel = math.ceil(4.0 * (g_e**-2) * math.log(2.0 / delta))
        kA = int(rng_sim.binomial(n_duel, 0.5 * (1.0 + edge_means[eA_loc])))
        kB = int(rng_sim.binomial(n_duel, 0.5 * (1.0 + edge_means[eB_loc])))
        cand = eA_loc if kA >= kB else eB_loc
        # Single fresh confirmation on cand
        pass_loc, p_conf = confirm_contestant(rng_sim, edge_means[cand], 1.0 / d, g_e, delta)
        loc_out = cand if pass_loc else None
        loc_pairs = pA + pB + 2 * n_duel + p_conf
        return det_alt, det_pairs, loc_out, loc_pairs

    null_det_ok = 0
    null_loc_ok = 0
    det_pairs_cap = 0
    loc_pairs_cap = 0
    for _ in range(n_null_trials):
        det_alt, dp, loc_out, lp = run_hybrid_loc_and_det(None, 1.0 / L, 1.0 / L, 1.0 / d)
        null_det_ok += int(not det_alt)
        null_loc_ok += int(loc_out is None)
        det_pairs_cap = dp
        loc_pairs_cap = lp

    star_det_ok = 0
    star_loc_ok = 0
    match_det_ok = 0
    match_loc_ok = 0
    for _, C_u, C_v, C_uv in haar_purities:
        for _ in range(trials_per_draw):
            det_alt, _, loc_out, _ = run_hybrid_loc_and_det(0, C_u, C_v, C_uv)
            star_det_ok += int(det_alt)
            star_loc_ok += int(loc_out == 0)

            det_alt2, _, loc_out2, _ = run_hybrid_loc_and_det(6, C_u, C_v, C_uv)
            match_det_ok += int(det_alt2)
            match_loc_ok += int(loc_out2 == 6)

    p_null_det = null_det_ok / n_null_trials
    p_null_loc = null_loc_ok / n_null_trials
    p_star_det = star_det_ok / n_null_trials
    p_star_loc = star_loc_ok / n_null_trials
    p_match_det = match_det_ok / n_null_trials
    p_match_loc = match_loc_ok / n_null_trials

    bal_star_det = 0.5 * (p_null_det + p_star_det)
    bal_match_det = 0.5 * (p_null_det + p_match_det)
    bal_star_loc = 0.5 * (p_null_loc + p_star_loc)
    bal_match_loc = 0.5 * (p_null_loc + p_match_loc)

    assert min(bal_star_det, bal_match_det, bal_star_loc, bal_match_loc) > 0.90

    # Compare hybrid LP value against pure-node cover (4/a_m^2) and pure-edge cover (9/e_m^2)
    pure_node_cost = 4.0 / (a_m**2)
    pure_edge_cost = 9.0 / (e_m**2)
    hybrid_cost = lp_info["lambda_primal"]

    return {
        "graph": "K_1_6_U_M_3",
        "m": m,
        "p": p,
        "h": npars["h"],
        "e_over_a_sq": (e_m / a_m) ** 2,
        "n_haar_draws": n_draws,
        "rejected_marginal_draws": rejected,
        "trials_per_case": n_null_trials,
        "min_puregap_ratio_to_em_over_3": min_puregap_ratio,
        "hybrid_lp_cost": hybrid_cost,
        "pure_node_cover_cost": pure_node_cost,
        "pure_edge_cover_cost": pure_edge_cost,
        "det_pairs_fixed_cap": det_pairs_cap,
        "loc_pairs_fixed_cap": loc_pairs_cap,
        "balanced_success_det_star_edge": bal_star_det,
        "balanced_success_det_matching_edge": bal_match_det,
        "balanced_success_loc_star_edge": bal_star_loc,
        "balanced_success_loc_matching_edge": bal_match_loc,
    }


# ---------------------------------------------------------------------------
# Quantum matrix checks, maximally entangled states and the Markov bound
# ---------------------------------------------------------------------------


def depolarize_state_density(rho: np.ndarray, n_qubits: int, p: float) -> np.ndarray:
    """Apply independent single-qubit depolarizing channel D_p^{otimes n_qubits}
    to a 2^n x 2^n density matrix exactly.
    """
    out = rho.reshape((2,) * (2 * n_qubits)).copy()
    for q in range(n_qubits):
        # Trace over qubit q (axes q and n_qubits + q) and replace by I/2
        # Move axes (q, n_qubits+q) to end
        perm = [i for i in range(2 * n_qubits) if i not in (q, n_qubits + q)] + [q, n_qubits + q]
        inv_perm = np.argsort(perm)
        tmp = np.transpose(out, perm)
        # Tr_q(tmp) has shape (...,)
        tr_q = tmp[..., 0, 0] + tmp[..., 1, 1]
        dep = np.zeros_like(tmp)
        dep[..., 0, 0] = 0.5 * tr_q
        dep[..., 1, 1] = 0.5 * tr_q
        mixed = (1.0 - p) * tmp + p * dep
        out = np.transpose(mixed, inv_perm)
    return out.reshape(1 << n_qubits, 1 << n_qubits)


def reduced_purity(rho: np.ndarray, n_qubits: int, keep_qubits: List[int]) -> float:
    dim_keep = 1 << len(keep_qubits)
    rest = [q for q in range(n_qubits) if q not in keep_qubits]
    tensor = rho.reshape((2,) * (2 * n_qubits))
    perm = keep_qubits + rest + [n_qubits + q for q in keep_qubits] + [n_qubits + q for q in rest]
    tmp = np.transpose(tensor, perm).reshape(dim_keep, 1 << len(rest), dim_keep, 1 << len(rest))
    red = np.einsum("aibi->ab", tmp)
    return float(np.real(np.trace(red @ red)))


def check_decision_matrices() -> Dict[str, object]:
    """Explicit matrix-level verification of:
    (1) Additive Pauli family rho_lin(mu, nu) on C_4 (m=1, 4 qubits, 4 nodes + 4 edges)
    (2) Orthogonal-support amplified family sigma(w1, w2, w3) on one edge (m=2, 4 qubits)
    (3) C_4 cross-edge degree-2K sharpness example at K=1 (T=2)
    """
    I2 = np.eye(2, dtype=complex)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    def kron_list(mats: List[np.ndarray]) -> np.ndarray:
        res = mats[0]
        for mat in mats[1:]:
            res = np.kron(res, mat)
        return res

    # (1) C_4 at m=1 (L=2, d=4, 4 qubits): V={0,1,2,3}, E={(0,1),(1,2),(2,3),(3,0)}
    edges_c4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
    p_c4 = 0.2
    t_c4 = (1.0 - p_c4) ** 2
    mu_vec = [0.12, -0.09, 0.15, -0.07]
    nu_vec = [0.11, -0.14, 0.08, -0.10]
    assert sum(abs(x) for x in mu_vec) + sum(abs(x) for x in nu_vec) <= 1.0

    op = np.eye(16, dtype=complex)
    for v in range(4):
        mats = [Z2 if q == v else I2 for q in range(4)]
        op += mu_vec[v] * kron_list(mats)
    for idx, (u, v) in enumerate(edges_c4):
        mats = [Z2 if q in (u, v) else I2 for q in range(4)]
        op += nu_vec[idx] * kron_list(mats)
    rho_lin = op / 16.0
    evals_lin = np.linalg.eigvalsh(rho_lin)
    assert evals_lin[0] > 0.0 and abs(np.real(np.trace(rho_lin)) - 1.0) < 1e-14

    omega_lin = depolarize_state_density(rho_lin, 4, p_c4)
    max_alpha_err = 0.0
    max_gamma_err = 0.0
    alphas_c4 = []
    for v in range(4):
        Cv = reduced_purity(omega_lin, 4, [v])
        av = Cv - 0.5
        alphas_c4.append(av)
        max_alpha_err = max(max_alpha_err, abs(av - (t_c4 / 2.0) * mu_vec[v] ** 2))
    for idx, (u, v) in enumerate(edges_c4):
        Cuv = reduced_purity(omega_lin, 4, [u, v])
        ge = (Cuv - 0.25) - 0.5 * (alphas_c4[u] + alphas_c4[v])
        max_gamma_err = max(max_gamma_err, abs(ge - (t_c4**2 / 4.0) * nu_vec[idx] ** 2))
    assert max_alpha_err < 1e-14 and max_gamma_err < 1e-14

    # (2) Orthogonal-support amplified edge family sigma(w1, w2, w3) at m=2 (L=4, d=16, 4 qubits)
    ket00 = np.zeros(4, dtype=complex)
    ket00[0] = 1.0
    proj00 = np.outer(ket00, ket00.conj())
    I4 = np.eye(4, dtype=complex)
    tau_u = np.kron(proj00, I4 / 4.0)
    tau_v = np.kron(I4 / 4.0, proj00)
    # 2 Bell pairs between (0,2) and (1,3): |Phi+_2> = 1/2 sum_{x in {0,1}^2} |x>_u |x>_v
    phi2 = np.zeros(16, dtype=complex)
    for x in range(4):
        phi2[x * 4 + x] = 0.5
    tau_uv = np.outer(phi2, phi2.conj())
    I16 = np.eye(16, dtype=complex)

    w1, w2, w3 = 0.25, 0.30, 0.35
    sigma_amp = (1.0 - w1 - w2 - w3) * (I16 / 16.0) + w1 * tau_u + w2 * tau_v + w3 * tau_uv
    evals_amp = np.linalg.eigvalsh(sigma_amp)
    assert evals_amp[0] > 0.0 and abs(np.real(np.trace(sigma_amp)) - 1.0) < 1e-14

    max_amp_err = 0.0
    for p_val in (0.0, 0.2, 0.5):
        npars = noise_params(2, p_val)
        omega_amp = depolarize_state_density(sigma_amp, 4, p_val)
        Cu = reduced_purity(omega_amp, 4, [0, 1])
        Cv = reduced_purity(omega_amp, 4, [2, 3])
        Cuv = reduced_purity(omega_amp, 4, [0, 1, 2, 3])
        au = Cu - 0.25
        av = Cv - 0.25
        guv = (Cuv - 1.0 / 16.0) - 0.25 * (au + av)
        max_amp_err = max(
            max_amp_err,
            abs(au - w1**2 * npars["alpha_prod"]),
            abs(av - w2**2 * npars["alpha_prod"]),
            abs(guv - w3**2 * npars["gamma_bell"]),
        )
    assert max_amp_err < 1e-14

    # (3) C_4 cross-edge degree-2K sharpness check at K=1 (T=2), m=1, p=0.1
    # Matching M = {(0,1), (2,3)}, cross-edge e' = (0,2), single-pair observable (I + F_0 F_2)/2.
    # Product pure states |00> on (0,1) and |00> on (2,3) have non-zero node purities alpha_0 = alpha_2 > 0.
    p_s = 0.1
    t_s = (1.0 - p_s) ** 2
    alpha0 = 0.5 * t_s  # C_0(D_p(|0><0|)) - 1/2 = (1+t)/2 - 1/2 = t/2
    psi00 = np.zeros(4, dtype=complex)
    psi00[0] = 1.0
    proj_e = np.outer(psi00, psi00.conj())
    max_cross_err = 0.0
    for lam1 in (-0.2, 0.0, 0.5, 1.0):
        for lam2 in (-0.2, 0.0, 0.4, 1.0):
            s1 = (1.0 - lam1) * (I4 / 4.0) + lam1 * proj_e
            s2 = (1.0 - lam2) * (I4 / 4.0) + lam2 * proj_e
            rho_p = np.kron(s1, s2)
            omega_p = depolarize_state_density(rho_p, 4, p_s)
            C02 = reduced_purity(omega_p, 4, [0, 2])
            q_exact = 0.5 * (1.0 + C02)
            # Polynomial in x1=lam1^2, x2=lam2^2 of degree 2 = 2K:
            x1, x2 = lam1**2, lam2**2
            q_poly = 0.5 * (1.0 + (0.5 + x1 * alpha0) * (0.5 + x2 * alpha0))
            max_cross_err = max(max_cross_err, abs(q_exact - q_poly))
    assert max_cross_err < 1e-14

    return {
        "c4_rho_lin_min_eig": float(evals_lin[0]),
        "c4_rho_lin_max_alpha_err": max_alpha_err,
        "c4_rho_lin_max_gamma_err": max_gamma_err,
        "edge_sigma_amp_min_eig": float(evals_amp[0]),
        "edge_sigma_amp_max_purity_err": max_amp_err,
        "c4_cross_edge_deg2K_max_err": max_cross_err,
        "c4_cross_edge_x1x2_coeff": 0.5 * (alpha0**2),
    }


def haar_unitary(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Mezzadri QR algorithm for exact Haar-distributed U(dim)."""
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph


def check_haar_me_and_conditioned_haar() -> Dict[str, object]:
    """Verify exact Haar-random maximally entangled state purities (C_u=C_v=1/L,
    E[gamma_e]=mu_ME) at m=2,3, then sample the conditioned distribution at m=5.
    """
    rng = np.random.default_rng(20261218)
    me_results = []
    for m in (2, 3):
        L = 2**m
        d = L**2
        for p in (0.2, 0.5):
            npars = noise_params(m, p)
            n_samp = 400 if m == 2 else 120
            gammas = []
            max_node_err = 0.0
            for _ in range(n_samp):
                U = haar_unitary(rng, L)
                psi = (U.reshape(-1)) / math.sqrt(L)  # (U otimes I)|Phi+_m>
                _, C_u, C_v, C_uv = exact_noisy_purities_two_block(psi, m, p)
                max_node_err = max(max_node_err, abs(C_u - 1.0 / L), abs(C_v - 1.0 / L))
                gammas.append(C_uv - 1.0 / d)
            emp_mean = float(np.mean(gammas))
            emp_se = float(np.std(gammas, ddof=1) / math.sqrt(n_samp))
            z_score = abs(emp_mean - npars["mu_me"]) / emp_se
            assert max_node_err < 1e-13
            assert z_score < 4.0, f"ME mean mismatch at m={m}, p={p}: z={z_score}"
            me_results.append(
                {
                    "m": m,
                    "p": p,
                    "n_samples": n_samp,
                    "max_node_purity_err_from_1_over_L": max_node_err,
                    "exact_mu_me": npars["mu_me"],
                    "empirical_mean_gamma": emp_mean,
                    "empirical_se": emp_se,
                    "z_score": z_score,
                }
            )

    # Check the amplification event on 30 conditioned draws at m=5, p=0.5.
    m5, p5 = 5, 0.5
    npars5 = noise_params(m5, p5)
    L5, d5 = npars5["L"], npars5["d"]
    beta5 = 8.0 * L5 / (L5**2 + 1.0)
    rng5 = np.random.default_rng(20261219)
    n_h5 = 30
    in_gamp = 0
    gammas5 = []
    while len(gammas5) < n_h5:
        z = rng5.normal(size=d5) + 1j * rng5.normal(size=d5)
        psi = z / np.linalg.norm(z)
        c_u_clean, C_u, C_v, C_uv = exact_noisy_purities_two_block(psi, m5, p5)
        if c_u_clean <= 0.25:
            au = C_u - 1.0 / L5
            av = C_v - 1.0 / L5
            ge = (C_uv - 1.0 / d5) - (au + av) / L5
            gammas5.append(ge)
            ok = (
                au <= 18.0 * npars5["a_m"] / (1.0 - beta5)
                and av <= 18.0 * npars5["a_m"] / (1.0 - beta5)
                and ge <= 18.0 * npars5["gamma_haar"] / (1.0 - beta5)
            )
            in_gamp += int(ok)

    return {
        "maximally_entangled_checks": me_results,
        "conditioned_haar_m5_p05": {
            "n_draws": n_h5,
            "exact_uncond_gamma_haar": npars5["gamma_haar"],
            "empirical_mean_gamma_cond": float(np.mean(gammas5)),
            "fraction_in_G_amp": in_gamp / n_h5,
        },
    }


def check_markov_and_ratios() -> Dict[str, object]:
    """Verify Markov Brothers' inequality sharpness on Chebyshev polynomials on [0,1],
    Cauchy-Schwarz inequality gamma_Bell >= mu_ME across m and p, and Lambda_0 table.
    """
    # Chebyshev sharpness: f_D(u) = (1 - (-1)^D T_D(2u - 1)) / 2 on [0,1]
    u_grid = np.linspace(0.0, 1.0, 4001)
    cheb_max_err = 0.0
    for D in range(1, 11):
        # T_D(t) = cos(D arccos t), T_D(-1) = (-1)^D, T_D'(-1) = (-1)^{D-1} D^2
        # f_D(u) = (1 - (-1)^D T_D(2u-1))/2 => f_D(0) = 0, f_D'(0) = D^2
        t_grid = 2.0 * u_grid - 1.0
        T_vals = np.cos(D * np.arccos(np.clip(t_grid, -1.0, 1.0)))
        f_vals = 0.5 * (1.0 - ((-1) ** D) * T_vals)
        assert np.min(f_vals) >= -1e-12 and np.max(f_vals) <= 1.0 + 1e-12
        # Exact derivative at 0 via polynomial differentiation of T_D(2u-1)
        # Build coefficients in Chebyshev basis
        c_cheb = np.zeros(D + 1)
        c_cheb[D] = 1.0
        p_t = np.polynomial.chebyshev.cheb2poly(c_cheb)
        # Derivative of T_D(t) at t=-1
        dp_t = np.polynomial.polynomial.polyder(p_t)
        deriv_at_0 = -((-1) ** D) * float(np.polynomial.polynomial.polyval(-1.0, dp_t))
        cheb_max_err = max(cheb_max_err, abs(deriv_at_0 - D**2))
    assert cheb_max_err < 1e-9

    # Cauchy-Schwarz check and Lambda_0 table
    min_ratio_all = float("inf")
    ratio_table = []
    for m in (2, 5, 10, 20, 40):
        L = 2**m
        d = L**2
        beta = 8.0 * L / (L**2 + 1.0) if m >= 5 else None
        for p in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 0.95):
            npars = noise_params(m, p)
            t = npars["t"]
            R_mp = npars["gamma_bell"] / npars["mu_me"]
            min_ratio_all = min(min_ratio_all, R_mp)
            assert R_mp >= 1.0 - 1e-12
            if p > 0.0 and m >= 2:
                assert R_mp > 1.0
            base_coh = 2.0 * math.sqrt(1.0 + 3.0 * t**2) / (1.0 + 3.0 * t)
            entry = {
                "m": m,
                "p": p,
                "R_mp_gamma_bell_over_mu_me": R_mp,
                "sqrt_R_mp": math.sqrt(R_mp),
                "asymp_base_pow_m": base_coh**m,
                "p_to_1_limit_sqrt": math.sqrt((4**m - 1.0) / (3.0 * m)),
            }
            if beta is not None:
                r1 = npars["a_m"] / npars["alpha_prod"]
                r2 = npars["gamma_haar"] / npars["gamma_bell"]
                lam0 = ((1.0 - beta) / 18.0) / ((2.0 * math.sqrt(r1) + math.sqrt(r2)) ** 2)
                entry["Lambda_0"] = lam0
                entry["sqrt_Lambda_0"] = math.sqrt(lam0)
            if m in (5, 10, 20, 40) and p in (0.0, 0.2, 0.5, 0.8, 0.95):
                ratio_table.append(entry)

    return {
        "chebyshev_markov_sharpness_max_err_D1_to_10": cheb_max_err,
        "min_gamma_bell_over_mu_me_grid": min_ratio_all,
        "scaling_table": ratio_table,
    }


def main() -> None:
    print("Running graph LP & half-integrality checks...")
    b1_lp = check_cover_lp()
    print(
        f"  Passed {b1_lp['num_instances_tested']} LP instances; "
        f"max half-int err={b1_lp['max_half_integrality_err']:.2e}, "
        f"max bip int err={b1_lp['max_bipartite_integrality_err']:.2e}, "
        f"max duality err={b1_lp['max_duality_rel_err']:.2e}"
    )

    print("Running graph constants & error-budget checks...")
    b1_const = check_cover_constants()
    print(
        f"  c_det={b1_const['c_det_exact']:.6e}, "
        f"c_loc(3eta^2)={b1_const['c_loc_exact_3eta2']:.6e}, "
        f"c_loc(rel)={b1_const['c_loc_exact_relative']:.6e}"
    )

    print("Running a conditioned complex Haar simulation on K_{1,6} U M_3...")
    b1_sim = check_hybrid_simulation()
    print(
        f"  Det bal success: star={b1_sim['balanced_success_det_star_edge']:.4f}, "
        f"match={b1_sim['balanced_success_det_matching_edge']:.4f}; "
        f"Loc bal success: star={b1_sim['balanced_success_loc_star_edge']:.4f}, "
        f"match={b1_sim['balanced_success_loc_matching_edge']:.4f}"
    )

    print("Running decision explicit density-matrix checks...")
    b2_mat = check_decision_matrices()
    print(
        f"  rho_lin err=({b2_mat['c4_rho_lin_max_alpha_err']:.2e}, {b2_mat['c4_rho_lin_max_gamma_err']:.2e}), "
        f"sigma_amp err={b2_mat['edge_sigma_amp_max_purity_err']:.2e}, "
        f"C4 deg-2K err={b2_mat['c4_cross_edge_deg2K_max_err']:.2e}"
    )

    print("Running decision Haar maximally entangled & conditioned Haar checks...")
    b2_haar = check_haar_me_and_conditioned_haar()
    print("  Haar ME & conditioned Haar checks passed.")

    print("Running decision Chebyshev Markov & scaling ratio checks...")
    b2_markov = check_markov_and_ratios()
    print(
        f"  Chebyshev Markov err={b2_markov['chebyshev_markov_sharpness_max_err_D1_to_10']:.2e}, "
        f"min gamma_Bell/mu_ME={b2_markov['min_gamma_bell_over_mu_me_grid']:.6f}"
    )

    results = {
        "breakthrough1_lp": b1_lp,
        "breakthrough1_constants": b1_const,
        "breakthrough1_hybrid_simulation": b1_sim,
        "breakthrough2_matrices": b2_mat,
        "breakthrough2_haar_checks": b2_haar,
        "breakthrough2_markov_and_ratios": b2_markov,
    }

    out_path = result_path("cover")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"All checks PASSED. Wrote {out_path}")


if __name__ == "__main__":
    main()
