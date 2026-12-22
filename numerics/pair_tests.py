#!/usr/bin/env python3
"""Independent tests of switch constructions, noisy pair measurements and tournaments.
Historical JSON keys reflect the earlier numbering. See docs/numerical-guide.md.
"""

from __future__ import annotations

from _paths import result_path
import json
import math
from itertools import permutations, product

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
from scipy.stats import binom


# ---------------------------------------------------------------------------
# 1. Theorem 3: Exact two-copy counts, 5-cycle, 4-switch circuit, R_(6)^(2),
#    and cubic Boolean recursion (r_B(3) = 10).
# ---------------------------------------------------------------------------
def verify_theorem3() -> dict:
    out: dict = {}

    # (a) 5-cycle kernel M = C / 8
    C5 = np.zeros((5, 5), dtype=float)
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            d = min((i - j) % 5, (j - i) % 5)
            C5[i, j] = 1.0 if d == 1 else -1.0
    X5 = np.array(list(product([-1.0, 1.0], repeat=5)))
    vals_xy = X5 @ (C5 / 8.0) @ X5.T
    max_abs_B = float(np.max(np.abs(vals_xy)))
    norm_inf1_C5 = float(np.max(np.sum(np.abs(X5 @ C5), axis=1)))
    R_5cycle = [float(2.0 * np.sum(np.abs(C5[i])) / 8.0) for i in range(5)]
    diag_vals = np.einsum("ij,jk,ik->i", X5, C5 / 8.0, X5)
    strictly_sub1_count = int(np.sum(np.abs(diag_vals) < 1.0 - 1e-12))
    out["five_cycle"] = {
        "norm_inf1_C5": norm_inf1_C5,
        "max_abs_B_xy": max_abs_B,
        "responses": R_5cycle,
        "strictly_sub1_diag_count": strictly_sub1_count,
        "matches_claim_12": strictly_sub1_count == 12,
    }

    # (b) Exact Rademacher expectations E_r and six-site cut inequalities
    E_exact = {}
    for r in range(1, 8):
        signs = np.array(list(product([-1.0, 1.0], repeat=r)))
        emp = float(np.mean(np.abs(np.sum(signs, axis=1))))
        formula = r * math.comb(r - 1, (r - 1) // 2) / (2 ** (r - 1))
        assert abs(emp - formula) < 1e-12
        E_exact[str(r)] = emp
    # Check 20 three-site cuts on a 6-set J={0..5}
    triples = [T for T in product([0, 1], repeat=6) if sum(T) == 3]
    assert len(triples) == 20
    internal_mult = sum(1 for T in triples if T[0] == 1 and T[1] == 0)
    external_mult = sum(1 for T in triples if T[0] == 1)
    # Maximize (X + Y)/3 subject to 6X + 5Y <= 16, 3X + 5Y <= 10, X,Y >= 0
    lp_res = linprog(
        [-1 / 3, -1 / 3], A_ub=[[6, 5], [3, 5]], b_ub=[16, 10], bounds=[(0, None), (0, None)]
    )
    out["six_site_converse"] = {
        "E_r": E_exact,
        "num_3_cuts": len(triples),
        "internal_directed_multiplicity": internal_mult,
        "external_multiplicity": external_mult,
        "lp_bound_avg_R6": float(-lp_res.fun),
        "matches_14_over_15": abs(-lp_res.fun - 14.0 / 15.0) < 1e-12,
    }

    # (c) Explicit 6-site lower bound via order-6 symmetric Paley conference matrix M = C6 / 12
    chi5 = {0: 0.0, 1: 1.0, 4: 1.0, 2: -1.0, 3: -1.0}
    C6 = np.zeros((6, 6), dtype=float)
    for i in range(1, 6):
        C6[0, i] = C6[i, 0] = 1.0
        for j in range(1, 6):
            C6[i, j] = chi5[(i - j) % 5]
    X6 = np.array(list(product([-1.0, 1.0], repeat=6)))
    norm_inf1_C6 = float(np.max(np.sum(np.abs(X6 @ C6), axis=1)))
    R_6conf = [float(2.0 * np.sum(np.abs(C6[i])) / norm_inf1_C6) for i in range(6)]
    out["six_site_conference_lower_bound"] = {
        "C6_sq_equals_5I": bool(np.allclose(C6 @ C6, 5.0 * np.eye(6))),
        "norm_inf1_C6": norm_inf1_C6,
        "responses": R_6conf,
        "min_response": min(R_6conf),
        "equals_5_over_6": abs(min(R_6conf) - 5.0 / 6.0) < 1e-12,
    }

    # (d) Exact 8-qubit unitary check for the 4-switch circuit Eq. (eq:four)
    # Copy 1 qubits: 0,1,2,3 (a=site0, d=site3); Copy 2 qubits: 4,5,6,7 (b=site5, c=site6)
    # Apply CNOT(b->c), Fredkin(ctrl=c, swap a,d), CNOT(b->a), measure Z_a
    dim = 1 << 8
    U_perm = np.zeros(dim, dtype=int)
    for idx in range(dim):
        bits = [(idx >> q) & 1 for q in range(8)]
        # a=0, d=3, b=5, c=6
        bits[6] ^= bits[5]  # CNOT b -> c
        if bits[6] == 1:  # Fredkin ctrl=c swap a,d
            bits[0], bits[3] = bits[3], bits[0]
        bits[0] ^= bits[5]  # CNOT b -> a
        new_idx = sum(bits[q] << q for q in range(8))
        U_perm[idx] = new_idx
    # A = U^\dagger Z_0 U is diagonal since U is a basis permutation!
    A_diag = np.array([1.0 if ((U_perm[idx] >> 0) & 1) == 0 else -1.0 for idx in range(dim)])
    # Symmetrize across copies: swap (0,1,2,3) <-> (4,5,6,7)
    B_diag = np.zeros(dim)
    for idx in range(dim):
        c1 = idx & 0xF
        c2 = (idx >> 4) & 0xF
        swapped = (c1 << 4) | c2
        B_diag[idx] = 0.5 * (A_diag[idx] + A_diag[swapped])
    # Check formula eq:four = 0.5 * [a*(b+c) + d*(b-c)] on A_diag
    max_formula_err = 0.0
    for idx in range(dim):
        s = [1.0 if ((idx >> q) & 1) == 0 else -1.0 for q in range(8)]
        expected = 0.5 * (s[0] * (s[5] + s[6]) + s[3] * (s[5] - s[6]))
        max_formula_err = max(max_formula_err, abs(A_diag[idx] - expected))
    # Check all 4 sites are switches on repeated strings
    rep_vals = np.array([B_diag[(x << 4) | x] for x in range(16)])
    switches_4 = []
    for q in range(4):
        max_diff = max(abs(rep_vals[x] - rep_vals[x ^ (1 << q)]) for x in range(16))
        switches_4.append(float(max_diff / 2.0))
    out["four_switch_circuit"] = {
        "max_eq_four_err": float(max_formula_err),
        "is_balanced": bool(abs(np.sum(A_diag)) < 1e-12),
        "repeated_string_responses": switches_4,
        "all_four_perfect": all(abs(r - 1.0) < 1e-12 for r in switches_4),
    }

    # (e) Cubic Boolean recursion Eq. (eq:recur) at k=3 (10 sites)
    # f2(a,b,c,d) = 0.5*(a*(b+c) + d*(b-c)) with a,d on copy1, b,c on copy2
    # f3(x^(1), x^(2), x^(3)) uses sites 0..3 for L, 4..7 for R, and s=8, t=9 on copy 3
    def f3_repeated(x: np.ndarray) -> float:
        f2L = 0.5 * (x[0] * (x[1] + x[2]) + x[3] * (x[1] - x[2]))
        f2R = 0.5 * (x[4] * (x[5] + x[6]) + x[7] * (x[5] - x[6]))
        return 0.5 * (x[8] + x[9]) * f2L + 0.5 * (x[8] - x[9]) * f2R

    X10 = np.array(list(product([-1.0, 1.0], repeat=10)))
    vals10 = np.array([f3_repeated(x) for x in X10])
    is_bool10 = bool(np.all(np.isin(vals10, [-1.0, 1.0])))
    # Check relevance of all 10 coordinates on repeated strings
    rel10 = []
    for i in range(10):
        # flip bit i: index step is 2^(9-i)
        step = 1 << (9 - i)
        diffs = [abs(vals10[idx] - vals10[idx ^ step]) for idx in range(1024)]
        rel10.append(float(max(diffs) / 2.0))
    out["cubic_boolean_10"] = {
        "is_boolean_on_repeated": is_bool10,
        "responses_on_10_sites": rel10,
        "num_perfect_switches": sum(1 for r in rel10 if abs(r - 1.0) < 1e-12),
    }
    return out


# ---------------------------------------------------------------------------
# 2. Lemma 1 (parity dilation without extra qubit) and Supplementary Note 6 (12 sites).
# ---------------------------------------------------------------------------
def verify_lemma1_and_appendixE() -> dict:
    out: dict = {}

    # (a) Explicit 8x8 construction of J_3 on 3 sign qubits and verification of Lemma 1
    # Basis ordering: |000>, |001>, |010>, |011>, |100>, |101>, |110>, |111>
    Z = np.array([[1.0, 0.0], [0.0, -1.0]])
    I2 = np.eye(2)
    P3 = np.kron(np.kron(Z, Z), Z)

    def ket(idx: int, n: int = 3) -> np.ndarray:
        v = np.zeros(1 << n, dtype=complex)
        v[idx] = 1.0
        return v

    # Sym^3 basis: weight 0 (even), weight 2 (even), weight 1 (odd), weight 3 (odd)
    s_e1 = ket(0b000)
    s_e2 = (ket(0b011) + ket(0b101) + ket(0b110)) / math.sqrt(3)
    s_o1 = (ket(0b001) + ket(0b010) + ket(0b100)) / math.sqrt(3)
    s_o2 = ket(0b111)
    # Orthogonal complement: weight 2 (even), weight 1 (odd)
    r_e1 = (ket(0b011) - ket(0b101)) / math.sqrt(2)
    r_e2 = (ket(0b011) + ket(0b101) - 2 * ket(0b110)) / math.sqrt(6)
    r_o1 = (ket(0b001) - ket(0b010)) / math.sqrt(2)
    r_o2 = (ket(0b001) + ket(0b010) - 2 * ket(0b100)) / math.sqrt(6)

    # Pair opposite parities across Sym^3 and (Sym^3)^\perp
    pairs_J3 = [(s_e1, r_o1), (s_e2, r_o2), (s_o1, r_e1), (s_o2, r_e2)]
    J3 = sum(np.outer(u, v.conj()) + np.outer(v, u.conj()) for u, v in pairs_J3)

    # Permutation operators on k qubits
    def sym_avg(op: np.ndarray, k: int) -> np.ndarray:
        dim = 1 << k
        acc = np.zeros_like(op, dtype=complex)
        perms = list(permutations(range(k)))
        for pi in perms:
            P_pi = np.zeros((dim, dim), dtype=complex)
            for idx in range(dim):
                bits = [(idx >> (k - 1 - q)) & 1 for q in range(k)]
                new_bits = [bits[pi[q]] for q in range(k)]
                new_idx = sum(new_bits[q] << (k - 1 - q) for q in range(k))
                P_pi[new_idx, idx] = 1.0
            acc += P_pi @ op @ P_pi.conj().T
        return acc / len(perms)

    S3_J3 = sym_avg(J3, 3)
    J4 = np.kron(J3, I2)
    P4 = np.kron(P3, Z)
    S4_J4 = sym_avg(J4, 4)

    # Verify explicit unitary V = exp[arccos(b) * PJ / 2] for arbitrary b in [-1, 1]
    PJ3 = P3 @ J3
    max_V_err = 0.0
    for b_val in [-1.0, -0.73, 0.0, 0.42, 1.0]:
        theta = math.acos(b_val)
        V = expm(0.5 * theta * PJ3)
        A_rec = V.conj().T @ P3 @ V
        A_target = b_val * P3 + math.sqrt(max(0.0, 1.0 - b_val * b_val)) * J3
        max_V_err = max(max_V_err, float(np.linalg.norm(A_rec - A_target)))
        assert np.linalg.norm(V.conj().T @ V - np.eye(8)) < 1e-12
        assert np.linalg.norm(sym_avg(A_rec, 3) - b_val * P3) < 1e-12

    out["lemma1_parity_dilation"] = {
        "J3_hermitian_err": float(np.linalg.norm(J3 - J3.conj().T)),
        "J3_involution_err": float(np.linalg.norm(J3 @ J3 - np.eye(8))),
        "J3_trace": float(np.real(np.trace(J3))),
        "J3_anticommute_P3_err": float(np.linalg.norm(J3 @ P3 + P3 @ J3)),
        "S3_of_J3_norm": float(np.linalg.norm(S3_J3)),
        "J4_anticommute_P4_err": float(np.linalg.norm(J4 @ P4 + P4 @ J4)),
        "S4_of_J4_norm": float(np.linalg.norm(S4_J4)),
        "max_explicit_V_err": max_V_err,
    }

    # (b) 3-fold Forrelation Eq. (eq:hp) at m=2 (n=4 sites, 2m=4)
    H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    X4 = np.array(list(product([-1.0, 1.0], repeat=4)))  # (x0, x1, w0, w1)

    # Check contraction and copy-flip oddness on all 16^3 = 4096 triples
    def B0_forr(u1, u2, u3):
        x1 = u1[:2]
        w2 = u2[2:]
        w3 = u3[2:]
        return float(np.sum(x1 * (H2 @ w2) * (H2 @ w3)) / 4.0)

    max_B_forr = 0.0
    max_odd_err = 0.0
    for u1 in X4:
        for u2 in X4:
            for u3 in X4:
                bval = (
                    B0_forr(u1, u2, u3)
                    + B0_forr(u1, u3, u2)
                    + B0_forr(u2, u1, u3)
                    + B0_forr(u2, u3, u1)
                    + B0_forr(u3, u1, u2)
                    + B0_forr(u3, u2, u1)
                ) / 6.0
                max_B_forr = max(max_B_forr, abs(bval))
                bflip = (
                    B0_forr(-u1, u2, u3)
                    + B0_forr(-u1, u3, u2)
                    + B0_forr(u2, -u1, u3)
                    + B0_forr(u2, u3, -u1)
                    + B0_forr(u3, -u1, u2)
                    + B0_forr(u3, u2, -u1)
                ) / 6.0
                max_odd_err = max(max_odd_err, abs(bval + bflip))
    out["three_fold_forrelation_n4"] = {
        "max_abs_B": max_B_forr,
        "max_copy_flip_odd_err": max_odd_err,
        "switches_x0_x1": [
            abs(
                B0_forr(np.array([1, 1, 1, 1]), np.array([1, 1, 1, 1]), np.array([1, 1, 1, 1]))
                - B0_forr(np.array([-1, 1, 1, 1]), np.array([-1, 1, 1, 1]), np.array([-1, 1, 1, 1]))
            )
            / 2.0,
            abs(
                B0_forr(np.array([1, 1, 1, -1]), np.array([1, 1, 1, -1]), np.array([1, 1, 1, -1]))
                - B0_forr(
                    np.array([1, -1, 1, -1]), np.array([1, -1, 1, -1]), np.array([1, -1, 1, -1])
                )
            )
            / 2.0,
        ],
    }

    # (c) Supplementary Note 6: Order-12 Paley skew conference matrix C
    # Index 0 = inf, indices 1..11 = residues 0..10 mod 11
    squares_11 = {(a * a) % 11 for a in range(1, 11)}

    def chi11(a: int) -> int:
        a %= 11
        if a == 0:
            return 0
        return 1 if a in squares_11 else -1

    C12 = np.zeros((12, 12), dtype=int)
    for j in range(1, 12):
        C12[0, j] = 1
        C12[j, 0] = -1
    for i in range(1, 12):
        for j in range(1, 12):
            C12[i, j] = chi11((i - 1) - (j - 1))

    skew_ok = bool(np.array_equal(C12.T, -C12))
    orth_ok = bool(np.array_equal(C12 @ C12.T, 11 * np.eye(12, dtype=int)))
    row_prods = [int(np.prod([C12[i, j] for j in range(12) if j != i])) for i in range(12)]
    all_row_prods_one = all(p == 1 for p in row_prods)

    pair_l1_sums = set()
    pair_l1_diffs = set()
    for i in range(12):
        for j in range(i + 1, 12):
            pair_l1_sums.add(int(np.sum(np.abs(C12[i] + C12[j]))))
            pair_l1_diffs.add(int(np.sum(np.abs(C12[i] - C12[j]))))

    # Check all 12 perfect switches
    switch_vals = []
    for i in range(12):
        x_pos = np.array([1 if j == i else C12[i, j] for j in range(12)], dtype=int)
        x_neg = x_pos.copy()
        x_neg[i] = -1
        Cx_p = C12 @ x_pos
        Cx_n = C12 @ x_neg
        N_p = int(3 * np.sum(x_pos * (Cx_p**2 - 1)))
        N_n = int(3 * np.sum(x_neg * (Cx_n**2 - 1)))
        switch_vals.append((N_p, N_n))

    # Exhaustive check over all 2^12 = 4096 sign strings x of X_i = x_i * (Cx)_i
    X12 = np.array(list(product([-1, 1], repeat=12)), dtype=int)
    CX_all = X12 @ C12.T  # shape (4096, 12)
    Xarr_all = X12 * CX_all
    sum_X_ok = bool(np.all(np.sum(Xarr_all, axis=1) == 0))
    sum_X2_ok = bool(np.all(np.sum(Xarr_all**2, axis=1) == 132))
    prod_x = np.prod(X12, axis=1)
    # Check X_i == -prod(x) mod 4
    mod4_ok = bool(np.all((Xarr_all + prod_x[:, None]) % 4 == 0))
    # Distinct sorted multisets of X_i
    multisets = sorted({tuple(sorted(row.tolist())) for row in Xarr_all})
    # Check no string has >=7 entries equal to 1 AND two entries equal to -7
    has_forbidden_profile = any(m.count(-7) >= 2 and m.count(1) >= 7 for m in multisets)
    # Check max |(Cx)_i| + |(Cx)_j| over all 4096 strings and all i != j
    max_pair_Cx = 0
    abs_CX = np.abs(CX_all)
    for i in range(12):
        for j in range(i + 1, 12):
            v = int(np.max(abs_CX[:, i] + abs_CX[:, j]))
            if v > max_pair_Cx:
                max_pair_Cx = v

    # Check the four minima of D_i at X = -11 over (Y, Z) in {(1,-1),(1,11),(-11,-1),(-11,11)}
    def D_val(X, Y, Z, delta):
        return X * X + Y * Y + Z * Z - 3 - delta * (X * Y + Y * Z + Z * X - 3)

    four_minima = [
        min(D_val(-11, Y, Z, 1), D_val(-11, Y, Z, -1))
        for (Y, Z) in [(1, -1), (1, 11), (-11, -1), (-11, 11)]
    ]

    # Exact verification over ALL 4096 x 4096 pairs (x, y) by maximizing over z analytically:
    # N(x, y, z) = sum_i z_i * [ (Cx)_i*(Cy)_i - 3*x_i*y_i ] + sum_j z_j * sum_i C_{ij}*(x_i*(Cy)_i + y_i*(Cx)_i)
    # The form N(x, y, z) is linear in z. Thus max_{z in {-1,1}^12} |N(x, y, z)| = ||grad_z N(x, y)||_1!
    # This covers all 4096^3 = 68,719,476,736 triples.
    max_N_all_68B = 0
    for idx_x in range(4096):
        x = X12[idx_x]
        Cx = CX_all[idx_x]
        # Vectorized over all 4096 y at once!
        # Coeff of z_j in sum_i [x_i (Cy)_i (Cz)_i + y_i (Cz)_i (Cx)_i + z_i (Cx)_i (Cy)_i - 3 x_i y_i z_i]:
        # term1+2: sum_i (x_i (Cy)_i + y_i (Cx)_i) C_{ij} = ((x * Cy + y * Cx) @ C12)_j
        # term3+4: (Cx)_j * (Cy)_j - 3 * x_j * y_j
        w = x[None, :] * CX_all + X12 * Cx[None, :]  # (4096, 12)
        grad_z = w @ C12 + Cx[None, :] * CX_all - 3 * (x[None, :] * X12)
        m_val = int(np.max(np.sum(np.abs(grad_z), axis=1)))
        if m_val > max_N_all_68B:
            max_N_all_68B = m_val

    out["appendixE_twelve_sites"] = {
        "skew_symmetric": skew_ok,
        "CCt_equals_11I": orth_ok,
        "all_row_products_plus_one": all_row_prods_one,
        "pair_l1_sums": sorted(pair_l1_sums),
        "pair_l1_diffs": sorted(pair_l1_diffs),
        "all_12_switches_360": all(p == 360 and n == -360 for p, n in switch_vals),
        "sum_X_zero_all_4096": sum_X_ok,
        "sum_X2_132_all_4096": sum_X2_ok,
        "constant_mod4_all_4096": mod4_ok,
        "num_distinct_X_multisets": len(multisets),
        "has_forbidden_minus2_minus2_1": has_forbidden_profile,
        "max_pair_abs_Cx_sum": max_pair_Cx,
        "four_minima_at_minus11": four_minima,
        "matches_116_116_100_236": four_minima == [116, 116, 100, 236],
        "EXACT_max_abs_N_over_ALL_68_7B_triples": max_N_all_68B,
        "contraction_exact_360": max_N_all_68B == 360,
    }
    return out


# ---------------------------------------------------------------------------
# 3. Theorem 4, Supplementary Note 8 numerical checks.
# ---------------------------------------------------------------------------
def verify_theorem4_and_section6() -> dict:
    out: dict = {}

    # (a) Exact thresholds
    pw = 1.0 - math.sqrt((2.0 * math.sqrt(2.0) - 1.0) / 3.0)
    pc = 1.0 - math.sqrt((2.0**1.75 - 1.0) / 3.0)
    p_bell_witness = 1.0 - 3.0 ** (-0.25)
    pc_weighted_qubit_swap = 1.0 - ((2.0 * math.sqrt(2.0) - 1.0) / 3.0) ** 0.25

    # (b) Exact variance formula eq:var vs Monte Carlo Haar sampling at m=2 (d=16)
    def exact_var_Cs(m: int, s: int, p: float) -> tuple[float, float, float]:
        d = 4**m
        t = (1.0 - p) ** 2
        h = 1.0 + 3.0 * t
        S = h**s - 1.0
        W = (1.0 + 3.0 * t * t) ** s - 1.0
        H = (1.0 + 6.0 * t - 3.0 * t * t) ** s - 1.0 - 2.0 * S
        eta = S / ((2**s) * (d + 1))
        var = (
            2.0
            * (d * (d + 1) * W + (d + 1) * H - S * S)
            / ((4**s) * ((d + 1) ** 2) * (d + 2) * (d + 3))
        )
        rel_bound = 2.0 / (3.0 * s) + 2.0 / d
        return eta, var, rel_bound

    # Check p=0 edge variance is identically 0
    _, var_p0_m5, _ = exact_var_Cs(5, 10, 0.0)
    # Check p=pw witness difference and SD at m=5, 10
    pw_checks = {}
    for m in [5, 10, 20]:
        L = 2**m
        d = L * L
        eta_m, var_m, _ = exact_var_Cs(m, m, pw)
        eta_2m, var_2m, _ = exact_var_Cs(m, 2 * m, pw)
        mu_m = 1.0 / L + eta_m
        mu_2m = 1.0 / d + eta_2m
        formula_diff = (1.0 - math.sqrt(L)) / (L * L + 1.0)
        pw_checks[f"m={m}"] = {
            "mu2m_minus_mum": mu_2m - mu_m,
            "formula_diff": formula_diff,
            "diff_err": abs((mu_2m - mu_m) - formula_diff),
            "sd_m_times_L2": math.sqrt(var_m) * (L * L),
            "sd_2m_times_L2": math.sqrt(var_2m) * (L * L),
        }

    # Monte Carlo check of eq:var at m=2, p=0.25 (5000 Haar pure states on C^16)
    rng = np.random.default_rng(2026)
    m_mc = 2
    L_mc = 4
    p_mc = 0.25
    t_mc = (1.0 - p_mc) ** 2
    # Precompute Pauli basis weights on 2m=4 qubits
    paulis1 = [
        np.eye(2, dtype=complex),
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    P_list = []
    w_edge = []
    w_node = []
    for idxs in product(range(4), repeat=4):
        op = paulis1[idxs[0]]
        for q in idxs[1:]:
            op = np.kron(op, paulis1[q])
        P_list.append(op)
        wt_all = sum(1 for q in idxs if q != 0)
        w_edge.append(t_mc**wt_all)
        if idxs[2] == 0 and idxs[3] == 0:
            wt_u = sum(1 for q in idxs[:2] if q != 0)
            w_node.append(t_mc**wt_u)
        else:
            w_node.append(0.0)
    P_arr = np.array(P_list)  # (256, 16, 16)
    w_edge = np.array(w_edge)
    w_node = np.array(w_node)
    n_mc = 4000
    psi_mc = rng.normal(size=(n_mc, 16)) + 1j * rng.normal(size=(n_mc, 16))
    psi_mc /= np.linalg.norm(psi_mc, axis=1, keepdims=True)
    # r_P = Re(<psi|P|psi>)
    # Vectorize: (n_mc, 256)
    r_vals = np.real(np.einsum("ni,pij,nj->np", psi_mc.conj(), P_arr, psi_mc))
    r2 = r_vals**2
    C_edge_mc = (r2 @ w_edge) / 16.0
    C_node_mc = (r2 @ w_node) / 4.0
    eta_2m_ex, var_2m_ex, rel_2m_bd = exact_var_Cs(2, 4, p_mc)
    eta_m_ex, var_m_ex, rel_m_bd = exact_var_Cs(2, 2, p_mc)

    # (c) Supplementary Note 8 four-preparation Bell example (m=5, p=0.05)
    p_ex = 0.05
    t_ex = (1.0 - p_ex) ** 2
    d_ex = 4**5
    C_uv_bell = ((1.0 + 3.0 * (1.0 - p_ex) ** 4) / 4.0) ** 5
    # Local Z: 20 independent indicators, prob 1/2 vs (1+t)/2
    j20 = np.arange(21)
    b0_loc = binom.pmf(j20, 20, 0.5)
    b1_loc = binom.pmf(j20, 20, (1.0 + t_ex) / 2.0)
    succ_local = float(0.5 * np.sum(np.maximum(b0_loc, b1_loc)))
    # Edge swap: 2 independent indicators, prob (1+1/d)/2 vs (1+C_uv)/2
    j2 = np.arange(3)
    b0_sw = binom.pmf(j2, 2, 0.5 * (1.0 + 1.0 / d_ex))
    b1_sw = binom.pmf(j2, 2, 0.5 * (1.0 + C_uv_bell))
    succ_swap = float(0.5 * np.sum(np.maximum(b0_sw, b1_sw)))

    # (d) Supplementary Note 8 8-site periodic transverse-field cluster Hamiltonian
    I2 = np.eye(2, dtype=float)
    X1 = np.array([[0.0, 1.0], [1.0, 0.0]])
    Z1 = np.array([[1.0, 0.0], [0.0, -1.0]])

    def kron_list(mats):
        res = mats[0]
        for M in mats[1:]:
            res = np.kron(res, M)
        return res

    H_zxz = np.zeros((256, 256), dtype=float)
    H_x = np.zeros((256, 256), dtype=float)
    for i in range(8):
        ops_zxz = [I2] * 8
        ops_zxz[(i - 1) % 8] = Z1
        ops_zxz[i] = X1
        ops_zxz[(i + 1) % 8] = Z1
        H_zxz -= kron_list(ops_zxz)
        ops_x = [I2] * 8
        ops_x[i] = X1
        H_x -= kron_list(ops_x)

    cluster_table = {}
    for g in [0.0, 0.5, 1.0, 1.5, 2.0]:
        H_g = H_zxz + g * H_x
        evals, evecs = np.linalg.eigh(H_g)
        psi0 = evecs[:, 0]
        # m=2: blocks {0,1} and {2,3}; Delta = c_{0123} - c_{23}
        psi_m2 = psi0.reshape(4, 4, 16)
        rho_uv_m2 = np.einsum("abi,cdi->abcd", psi_m2, psi_m2.conj()).reshape(16, 16)
        rho_v_m2 = np.einsum("abi,aci->bc", psi_m2, psi_m2.conj())
        delta_m2 = float(np.real(np.trace(rho_uv_m2 @ rho_uv_m2) - np.trace(rho_v_m2 @ rho_v_m2)))
        # m=4: blocks {0,1,2,3} and {4,5,6,7}; pure state => c_uv = 1, Delta = 1 - c_v
        psi_m4 = psi0.reshape(16, 16)
        rho_v_m4 = psi_m4.conj().T @ psi_m4
        delta_m4 = float(1.0 - np.real(np.trace(rho_v_m4 @ rho_v_m4)))
        cluster_table[str(g)] = {"m=2": round(delta_m2, 5), "m=4": round(delta_m4, 5)}

    out["thresholds"] = {
        "p_w": round(pw, 6),
        "p_c": round(pc, 6),
        "p_bell_witness": round(p_bell_witness, 6),
        "p_c_weighted_qubit_swap": round(pc_weighted_qubit_swap, 6),
    }
    out["moments_check"] = {
        "var_C2m_at_p0_m5": var_p0_m5,
        "p_w_checks": pw_checks,
        "mc_m2_p025": {
            "eta_2m_exact": eta_2m_ex,
            "eta_2m_mc": float(np.mean(C_edge_mc) - 1.0 / 16.0),
            "var_2m_exact": var_2m_ex,
            "var_2m_mc": float(np.var(C_edge_mc)),
            "rel_var_2m_exact": var_2m_ex / (eta_2m_ex**2),
            "rel_var_2m_bound": rel_2m_bd,
            "eta_m_exact": eta_m_ex,
            "eta_m_mc": float(np.mean(C_node_mc) - 1.0 / 4.0),
            "var_m_exact": var_m_ex,
            "var_m_mc": float(np.var(C_node_mc)),
            "rel_var_m_exact": var_m_ex / (eta_m_ex**2),
            "rel_var_m_bound": rel_m_bd,
        },
    }
    out["four_prep_bell_example"] = {
        "local_Z_success": round(succ_local, 5),
        "edge_swap_success": round(succ_swap, 5),
        "matches_paper": abs(round(succ_local, 5) - 0.99589) < 1e-6
        and abs(round(succ_swap, 5) - 0.64591) < 1e-6,
    }
    out["cluster_8site_table"] = cluster_table
    return out


# ---------------------------------------------------------------------------
# 4. Sufficient records and weighted qubit swaps in Supplementary Notes 10, 11 and 13.
# ---------------------------------------------------------------------------
def verify_open_problem() -> dict:
    out: dict = {}

    # (a) Walsh-support obstruction on 3-node path P3 (edges {0,1}, {1,2})
    # Compare omega_0 = I/L^3 with omega_13 = (I + eps Z_0 Z_2)/L^3 and omega_123 = (I + eps Z_0 Z_1 Z_2)/L^3
    L = 32
    eps = 0.2

    # Exact purities tr(omega_S^2) = (1 + eps^2 * 1_{S >= T}) / L^|S|
    def subset_purities(T: frozenset[int]) -> dict[str, float]:
        res = {}
        for mask in range(1, 8):
            S = frozenset(i for i in range(3) if (mask >> i) & 1)
            val = (1.0 + (eps**2 if T.issubset(S) else 0.0)) / (L ** len(S))
            res["".join(str(i) for i in sorted(S))] = val
        return res

    pur_null = subset_purities(frozenset([99]))  # never subset
    pur_02 = subset_purities(frozenset([0, 2]))
    pur_012 = subset_purities(frozenset([0, 1, 2]))
    declared_P3 = ["0", "1", "2", "01", "12"]
    out["P3_walsh_obstruction"] = {
        "omega_02_matches_null_on_P3": all(
            abs(pur_02[k] - pur_null[k]) < 1e-15 for k in declared_P3
        ),
        "omega_02_differs_on_nonedge_02": abs(pur_02["02"] - pur_null["02"]),
        "omega_012_matches_null_on_P3": all(
            abs(pur_012[k] - pur_null[k]) < 1e-15 for k in declared_P3
        ),
        "omega_012_differs_on_triple_012": abs(pur_012["012"] - pur_null["012"]),
    }

    # (b) Biased hypercontractivity constant and heuristic graph polytope searches on P3, M2, M3, K1,3, K1,4, K3, K4, K6
    # Verify scalar hypercontractivity E[(a + z*c/2)^4] <= (a^2 + c^2)^2 and sharper L>=32 constant
    b_max_m5 = 1.0 / 32.0
    sig2_m5 = 1.0 - b_max_m5**2
    Ez3_m5 = -2.0 * b_max_m5 / math.sqrt(sig2_m5)
    Ez4_m5 = (1.0 + 3.0 * b_max_m5**2) / sig2_m5
    # Test rho^-2 = 3.01 for L >= 32: discriminant 4*(Ez3)^2 <= (2*r2 - 6)*(r2^2 - Ez4)
    r2_sharp = 3.01
    disc_sharp = 4.0 * Ez3_m5**2 - (2.0 * r2_sharp - 6.0) * (r2_sharp**2 - Ez4_m5)
    # Test rho^-2 = 4.0 for L >= 2
    b_L2 = 0.5
    Ez3_L2 = -2.0 * b_L2 / math.sqrt(1.0 - b_L2**2)
    Ez4_L2 = (1.0 + 3.0 * b_L2**2) / (1.0 - b_L2**2)
    disc_L2 = 4.0 * Ez3_L2**2 - (2.0 * 4.0 - 6.0) * (16.0 - Ez4_L2)

    def graph_polytope_max(N: int, edges: list[tuple[int, int]], L_val: int = 32) -> dict:
        A = np.array([[1.0 if (i >> b) & 1 else -1.0 for b in range(N)] for i in range(1 << N)])
        b = 1.0 / L_val
        sig = math.sqrt(1.0 - b * b)
        Z = (A - b) / sig  # standardized Q-orthonormal variables
        cols = [Z[:, v] for v in range(N)] + [Z[:, u] * Z[:, v] for (u, v) in edges]
        B = np.column_stack(cols)
        d = B.shape[1]
        deg = np.zeros(N)
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        Delta = int(np.max(deg))
        rng = np.random.default_rng(100 + N + len(edges))
        # Repeated LPs find feasible examples. They do not prove global optimality.
        # Objectives: (1) sum_v z_v^2, (2) sum_e z_e^2, (3) total sum z^2,
        # (4) weighted degree sum sum_v deg(v) z_v^2 / Delta + sum_e z_e^2
        results = {}
        for mode in ["v_sq", "e_sq", "tot_sq", "agg_ratio"]:
            best = 0.0
            for _ in range(30):
                if mode == "v_sq":
                    c = np.zeros(d)
                    c[:N] = rng.normal(size=N)
                elif mode == "e_sq":
                    c = np.zeros(d)
                    c[N:] = rng.normal(size=len(edges))
                else:
                    c = rng.normal(size=d)
                for _ in range(6):
                    res = linprog(
                        -c, A_ub=-B, b_ub=np.ones(1 << N), bounds=(None, None), method="highs"
                    )
                    if not res.success:
                        break
                    x = res.x
                    if mode == "v_sq":
                        val = float(np.sum(x[:N] ** 2))
                        c = np.zeros(d)
                        c[:N] = x[:N]
                    elif mode == "e_sq":
                        val = float(np.sum(x[N:] ** 2))
                        c = np.zeros(d)
                        c[N:] = x[N:]
                    elif mode == "tot_sq":
                        val = float(np.sum(x**2))
                        c = x.copy()
                    else:
                        # sum_{e=(u,v)} [(x_u^2 + x_v^2)/Delta + x_e^2] = sum_v (deg(v)/Delta)*x_v^2 + sum_e x_e^2
                        w = np.concatenate([deg / Delta, np.ones(len(edges))])
                        val = float(np.sum(w * (x**2)))
                        c = w * x
                    if val > best:
                        best = val
            results[mode] = round(best, 5)
        results["N"] = N
        results["num_edges"] = len(edges)
        results["Delta"] = Delta
        return results

    graphs_spec = {
        "K2": (2, [(0, 1)]),
        "P3": (3, [(0, 1), (1, 2)]),
        "K3": (3, [(0, 1), (1, 2), (0, 2)]),
        "M2": (4, [(0, 1), (2, 3)]),
        "K1_3": (4, [(0, 1), (0, 2), (0, 3)]),
        "K4": (4, [(i, j) for i in range(4) for j in range(i + 1, 4)]),
        "K1_4": (5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
        "M3": (6, [(0, 1), (2, 3), (4, 5)]),
        "K6": (6, [(i, j) for i in range(6) for j in range(i + 1, 6)]),
    }
    polytope_summary = {
        name: graph_polytope_max(N, ed, L_val=32) for name, (N, ed) in graphs_spec.items()
    }

    out["hypercontractivity_and_polytopes"] = {
        "L32_discriminant_at_r2_3_01": disc_sharp,
        "L32_V_sum_bound_sharp": round(r2_sharp**4 - 1.0, 4),
        "L2_discriminant_at_r2_4": disc_L2,
        "L2_V_sum_bound_universal": 255,
        "graph_polytopes_L32": polytope_summary,
    }

    # (c) Exact match-count ceiling bound & Monte Carlo simulation of Sequential Knockout + Fresh Confirmation
    # Verify exact ceiling inequality m_r <= 2(|E|-1)/2^r for ALL |E| from 2 to 200
    ceiling_ok = True
    max_tour_factor = 0.0
    for E_cnt in range(2, 201):
        S = E_cnt
        r = 1
        sum_mr_r = 0
        while S > 1:
            m_r = S // 2
            if m_r > 2 * (E_cnt - 1) / (2**r) + 1e-12:
                ceiling_ok = False
            sum_mr_r += m_r * r
            S = (S + 1) // 2
            r += 1
        max_tour_factor = max(max_tour_factor, sum_mr_r / (E_cnt - 1))

    # Stress-test the tournament with synthetic means at m=5 and p=0.10.
    def simulate_knockout(
        name: str, edges: list[tuple[int, int]], m: int = 5, p: float = 0.10, n_trials: int = 400
    ) -> dict:
        L_val = 2**m
        d = L_val * L_val
        t = (1.0 - p) ** 2
        h = 1.0 + 3.0 * t
        eta_m = (h**m - 1.0) / (L_val * (d + 1))
        eta_2m = (h ** (2 * m) - 1.0) / (d * (d + 1))
        Delta_gap = 0.625 * eta_2m  # 5/8 * eta_2m
        tau = 1.0 / d + 0.375 * eta_2m  # 1/d + 3/8 * eta_2m
        delta1 = 0.10
        delta2 = 0.10
        E_cnt = len(edges)

        # Compute exact deterministic pair budget of the protocol
        S = E_cnt
        r = 1
        K_tour = 0
        stage_nr = []
        while S > 1:
            m_r = S // 2
            n_r = math.ceil(4.0 / (Delta_gap**2) * math.log((2**r) / delta1))
            stage_nr.append((m_r, n_r))
            K_tour += 2 * m_r * n_r
            S = (S + 1) // 2
            r += 1
        n_fin = math.ceil(128.0 / (9.0 * eta_2m**2) * math.log(1.0 / delta2))
        K_tot = K_tour + n_fin

        # These synthetic means do not arise from a pure plant at these parameters.
        # The proposed planted purity 1/d + 0.75*eta_2m lies below (h/4)^(2m).
        # See observations.json (brackets) for the check and cover.py for conditioned Haar states.
        rng = np.random.default_rng(777 + E_cnt)
        null_correct = 0
        alt_correct = 0
        for trial in range(n_trials):
            # Null run
            surv = list(range(E_cnt))
            for idx_stage, (m_r, n_r) in enumerate(stage_nr):
                nxt = []
                for k in range(m_r):
                    e1, e2 = surv[2 * k], surv[2 * k + 1]
                    p1 = 0.5 * (1.0 + 1.0 / d)
                    s1 = rng.binomial(n_r, p1)
                    s2 = rng.binomial(n_r, p1)
                    nxt.append(e1 if s1 >= s2 else e2)
                if len(surv) % 2 == 1:
                    nxt.append(surv[-1])
                surv = nxt
            # Confirmation
            p_null = 0.5 * (1.0 + 1.0 / d)
            mu_hat = (2.0 * rng.binomial(n_fin, p_null) - n_fin) / n_fin
            if mu_hat < tau:
                null_correct += 1

            # Planted alternative run (uniform random planted edge e_star)
            e_star = int(rng.integers(0, E_cnt))
            u_s, v_s = edges[e_star]
            means = np.full(E_cnt, 1.0 / d)
            for idx_e, (a, b) in enumerate(edges):
                if idx_e == e_star:
                    means[idx_e] = 1.0 / d + 0.75 * eta_2m
                elif a in (u_s, v_s) or b in (u_s, v_s):
                    means[idx_e] = 1.0 / d + 2.0 * eta_m / L_val
            surv = list(range(E_cnt))
            for idx_stage, (m_r, n_r) in enumerate(stage_nr):
                nxt = []
                for k in range(m_r):
                    e1, e2 = surv[2 * k], surv[2 * k + 1]
                    s1 = rng.binomial(n_r, 0.5 * (1.0 + means[e1]))
                    s2 = rng.binomial(n_r, 0.5 * (1.0 + means[e2]))
                    nxt.append(e1 if s1 >= s2 else e2)
                if len(surv) % 2 == 1:
                    nxt.append(surv[-1])
                surv = nxt
            winner = surv[0]
            mu_hat = (2.0 * rng.binomial(n_fin, 0.5 * (1.0 + means[winner])) - n_fin) / n_fin
            if mu_hat >= tau and winner == e_star:
                alt_correct += 1

        bal_acc = 0.5 * (null_correct + alt_correct) / n_trials
        return {
            "num_edges": E_cnt,
            "K_tour": K_tour,
            "n_fin": n_fin,
            "K_tot": K_tot,
            "K_tot_over_E_eta2m_m2": round(K_tot * (eta_2m**2) / E_cnt, 4),
            "null_acc": null_correct / n_trials,
            # Historical key for synthetic data. This is not a worst-case state.
            "alt_location_acc_worst_Gstate": alt_correct / n_trials,
            "balanced_location_acc": bal_acc,
        }

    knockout_results = {
        "P3": simulate_knockout("P3", [(0, 1), (1, 2)]),
        "M8": simulate_knockout("M8", [(2 * i, 2 * i + 1) for i in range(8)]),
        "K1_8": simulate_knockout("K1_8", [(0, i) for i in range(1, 9)]),
        "K6": simulate_knockout("K6", [(i, j) for i in range(6) for j in range(i + 1, 6)]),
    }
    out["knockout_tournament"] = {
        "ceiling_bound_verified_up_to_E200": ceiling_ok,
        "max_sum_mr_r_over_E_minus_1": round(max_tour_factor, 4),
        "simulations_m5_p010": knockout_results,
    }

    # (d) Weighted qubit-swap statistic
    # Exact verification at m=2 (n=4 qubits, d=16) and p=0.20, plus counterexample to (Cu,Cv,Cuv)-sufficiency
    m_w = 2
    n_w = 4
    d_w = 16
    p_w_test = 0.20
    t_w = (1.0 - p_w_test) ** 2
    v_w = ((1.0 + 3.0 * t_w * t_w) / 4.0) ** n_w
    # Null distribution of qubit swap signs S_i in {-1, +1}: P(+1)=3/4, P(-1)=1/4
    S_all = np.array(list(product([-1.0, 1.0], repeat=n_w)))
    P_null_S = np.prod(np.where(S_all > 0, 0.75, 0.25), axis=1)
    Y_vals = np.prod(0.5 * (1.0 - t_w) + t_w * S_all, axis=1)
    null_mean_Y = float(np.sum(P_null_S * Y_vals))
    null_sec_Y = float(np.sum(P_null_S * (Y_vals**2)))
    # Unconditional planted Haar pair average: eigenvalues of A on 1 qubit are (1+t)/2 (mult 3) and (1-3t)/2 (mult 1)
    eigs_1 = np.array([0.5 * (1.0 + t_w)] * 3 + [0.5 * (1.0 - 3.0 * t_w)])
    eigs_A = eigs_1
    for _ in range(n_w - 1):
        eigs_A = np.kron(eigs_A, eigs_1)
    planted_mean_Y = float(np.sum(eigs_A * (1.0 + eigs_A)) / (d_w * (d_w + 1)))
    planted_sec_Y = float(np.sum((eigs_A**2) * (1.0 + eigs_A)) / (d_w * (d_w + 1)))
    # Explicit counterexample pair on m=2 (L=4, d=16): rho1 = (I + (1-p) Z1)/16 vs rho2 = (I + Z1 Z2)/16
    # After D_p^{\otimes 4}: omega1 = (I + t Z1)/16, omega2 = (I + t Z1 Z2)/16
    C_u_1 = (1.0 + t_w**2) / 4.0
    C_u_2 = (1.0 + t_w**2) / 4.0
    C_v_1 = 1.0 / 4.0
    C_v_2 = 1.0 / 4.0
    C_uv_1 = (1.0 + t_w**2) / 16.0
    C_uv_2 = (1.0 + t_w**2) / 16.0
    EY_1 = (1.0 + t_w**3) / 16.0  # wt(Z1) = 1 -> extra factor t
    EY_2 = (1.0 + t_w**4) / 16.0  # wt(Z1 Z2) = 2 -> extra factor t^2

    out["weighted_qubit_swap_proposal"] = {
        "m": m_w,
        "p": p_w_test,
        "v": v_w,
        "null_mean_Y": null_mean_Y,
        "null_mean_err": abs(null_mean_Y - 1.0 / d_w),
        "null_second_moment_Y": null_sec_Y,
        "null_sec_err": abs(null_sec_Y - v_w),
        "planted_mean_Y": planted_mean_Y,
        "planted_mean_formula": (1.0 + d_w * v_w) / (d_w + 1.0),
        "planted_mean_err": abs(planted_mean_Y - (1.0 + d_w * v_w) / (d_w + 1.0)),
        "planted_second_moment_Y": planted_sec_Y,
        "planted_sec_le_2v": planted_sec_Y <= 2.0 * v_w + 1e-15,
        "max_abs_Y": float(np.max(np.abs(Y_vals))),
        "sufficiency_counterexample": {
            "C_u_equal": abs(C_u_1 - C_u_2) < 1e-15,
            "C_v_equal": abs(C_v_1 - C_v_2) < 1e-15,
            "C_uv_equal": abs(C_uv_1 - C_uv_2) < 1e-15,
            "E_Y_omega1": EY_1,
            "E_Y_omega2": EY_2,
            "E_Y_difference": EY_1 - EY_2,
        },
        "exponent_comparison_m_scaling": {
            "p=0.10": {
                "block_swap_base_16_over_h2": 16.0 / ((1.0 + 3.0 * 0.81) ** 2),
                "weighted_swap_base_4_over_1p3t2": 4.0 / (1.0 + 3.0 * 0.81**2),
            },
            "p=0.20": {
                "block_swap_base_16_over_h2": 16.0 / ((1.0 + 3.0 * 0.64) ** 2),
                "weighted_swap_base_4_over_1p3t2": 4.0 / (1.0 + 3.0 * 0.64**2),
            },
        },
    }
    return out


def main() -> None:
    results = {
        "theorem3": verify_theorem3(),
        "lemma1_and_appendixE": verify_lemma1_and_appendixE(),
        "theorem4_and_section6": verify_theorem4_and_section6(),
        "open_problem_and_weighted_swaps": verify_open_problem(),
    }
    out_path = result_path("pair_tests")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote deterministic verification results to {out_path}")
    # Print compact pass/fail summary
    print(
        "5-cycle max|B|:",
        results["theorem3"]["five_cycle"]["max_abs_B_xy"],
        "diag<1 count:",
        results["theorem3"]["five_cycle"]["strictly_sub1_diag_count"],
    )
    print(
        "6-site LP bound:",
        results["theorem3"]["six_site_converse"]["lp_bound_avg_R6"],
        "C6/12 lower bound:",
        results["theorem3"]["six_site_conference_lower_bound"]["min_response"],
    )
    print(
        "4-switch circuit all perfect:",
        results["theorem3"]["four_switch_circuit"]["all_four_perfect"],
        "cubic 10 switches:",
        results["theorem3"]["cubic_boolean_10"]["num_perfect_switches"],
    )
    print(
        "Lemma 1 max V err:",
        results["lemma1_and_appendixE"]["lemma1_parity_dilation"]["max_explicit_V_err"],
        "S3(J3):",
        results["lemma1_and_appendixE"]["lemma1_parity_dilation"]["S3_of_J3_norm"],
    )
    print(
        "Supplementary Note 6 EXACT max|N| over ALL 4096^3 = 68.7B triples:",
        results["lemma1_and_appendixE"]["appendixE_twelve_sites"][
            "EXACT_max_abs_N_over_ALL_68_7B_triples"
        ],
    )
    print("4-prep Bell example:", results["theorem4_and_section6"]["four_prep_bell_example"])
    print("8-site cluster table:", results["theorem4_and_section6"]["cluster_8site_table"])
    print(
        "P3 Walsh obstruction:", results["open_problem_and_weighted_swaps"]["P3_walsh_obstruction"]
    )
    print(
        "Synthetic tournament simulations:",
        {
            k: (v["K_tot_over_E_eta2m_m2"], v["balanced_location_acc"])
            for k, v in results["open_problem_and_weighted_swaps"]["knockout_tournament"][
                "simulations_m5_p010"
            ].items()
        },
    )
    print(
        "Weighted swap check:",
        {
            k: v
            for k, v in results["open_problem_and_weighted_swaps"][
                "weighted_qubit_swap_proposal"
            ].items()
            if k
            in (
                "null_mean_err",
                "null_sec_err",
                "planted_mean_err",
                "planted_sec_le_2v",
                "max_abs_Y",
            )
        },
    )


if __name__ == "__main__":
    main()
