#!/usr/bin/env python3
"""Numerical checks of binary measurements on one, two and three copies.

The tests cover loss of response under dephasing, symmetric kernels,
Boolean targets and the construction of joint projective measurements.
Some checks enumerate all basis inputs. A comparison on random states
can expose a discrepancy but cannot certify sufficiency on its own.
"""

from _output import output_file
import json
import math
import time
from fractions import Fraction
from itertools import product, permutations
import numpy as np

rng = np.random.default_rng(20261217)


# ---------------------------------------------------------------------------
# Matrices, input signs and copy permutations
# ---------------------------------------------------------------------------

I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def pauli_on_site(pauli, site, n):
    mats = [I2] * n
    mats[site] = pauli
    return kron_list(mats)


def z_eigenvalues_table(n):
    """Return array of shape (2^n, n) where row idx has Z eigenvalues (+1 for |0>, -1 for |1>)."""
    bits = np.array(list(product([0, 1], repeat=n)), dtype=np.int64)
    return 1 - 2 * bits  # 0 -> +1, 1 -> -1


def dephase_Z(rho):
    return np.diag(np.diag(rho))


def copy_perm_matrix(d, perm):
    """Return the matrix that permutes the k copies of a d-dimensional state."""
    k = len(perm)
    dim = d**k
    P = np.zeros((dim, dim), dtype=np.complex128)
    inv_perm = [0] * k
    for idx, p in enumerate(perm):
        inv_perm[p] = idx
    strides = [d ** (k - 1 - t) for t in range(k)]
    for tup in product(range(d), repeat=k):
        col = sum(tup[t] * strides[t] for t in range(k))
        row_tup = tuple(tup[inv_perm[t]] for t in range(k))
        row = sum(row_tup[t] * strides[t] for t in range(k))
        P[row, col] = 1.0
    return P


def symmetrize_op(op, d, k):
    out = np.zeros_like(op, dtype=np.complex128)
    perms = list(permutations(range(k)))
    for perm in perms:
        P = copy_perm_matrix(d, perm)
        out += P @ op @ P.conj().T
    return out / len(perms)


def random_density_matrix(dim):
    G = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho = G @ G.conj().T
    return rho / np.trace(rho)


def z_vector_of_state(rho, n):
    zs = []
    for i in range(n):
        Zi = pauli_on_site(Z2, i, n)
        zs.append(float(np.real(np.trace(Zi @ rho))))
    return np.array(zs)


def sylvester_hadamard(q):
    H = np.array([[1]], dtype=np.int64)
    H2 = np.array([[1, 1], [1, -1]], dtype=np.int64)
    for _ in range(q):
        H = np.kron(H, H2)
    return H


def kron_power(rho, k):
    out = rho
    for _ in range(k - 1):
        out = np.kron(out, rho)
    return out


# ---------------------------------------------------------------------------
# Test 1. Loss of reset response after dephasing on one copy
# ---------------------------------------------------------------------------


def test_d1_1_robust_dequantization():
    """Check the dephasing example on two to five qubits.

    A = 2 eps Z_0 times the projector onto |+> at every other site.
    The ambiguity is eps. The initial response 2 eps is reduced by the
    factor 2^(-(n-1)) when the other qubits lose their coherence.
    """
    records = []
    plus_proj = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    for n in [2, 3, 4, 5]:
        P_bar = kron_list([plus_proj] * (n - 1))
        for eps in [0.1, 0.25, 0.5]:
            A = 2.0 * eps * np.kron(Z2, P_bar)
            op_norm = float(np.linalg.norm(A, ord=2))
            # Upper bound on D: ||A - eps * Z_0||_inf
            Z0 = pauli_on_site(Z2, 0, n)
            D_upper = float(np.linalg.norm(A - eps * Z0, ord=2))
            # Witness pair with identical Z-marginals:
            # rho = |0><0| \otimes P_bar, sigma = |0><0| \otimes (I - P_bar)/(d_bar - 1)
            d_bar = 2 ** (n - 1)
            ket0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
            ket1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
            rho = np.kron(ket0, P_bar)
            sigma = np.kron(ket0, (np.eye(d_bar) - P_bar) / (d_bar - 1))
            z_diff = float(np.max(np.abs(z_vector_of_state(rho, n) - z_vector_of_state(sigma, n))))
            q_rho = 0.5 * (1.0 - float(np.real(np.trace(A @ rho))))
            q_sig = 0.5 * (1.0 - float(np.real(np.trace(A @ sigma))))
            D_lower = abs(q_rho - q_sig)

            # Reset response on coherent state tau = P_bar:
            rho0 = np.kron(ket0, P_bar)
            rho1 = np.kron(ket1, P_bar)
            R_coh = abs(
                0.5 * (1.0 - float(np.real(np.trace(A @ rho0))))
                - 0.5 * (1.0 - float(np.real(np.trace(A @ rho1))))
            )

            # Dephased channel tilde_A = Z(A)
            A_tilde = dephase_Z(A)
            # Check tilde_A == (2*eps / d_bar) * Z0
            tilde_err = float(np.linalg.norm(A_tilde - (2.0 * eps / d_bar) * Z0, ord=2))
            R_tilde = 2.0 * eps / d_bar
            records.append(
                {
                    "n": n,
                    "eps": eps,
                    "op_norm_A": op_norm,
                    "D_upper": D_upper,
                    "D_lower": D_lower,
                    "witness_z_diff": z_diff,
                    "R_coherent": R_coh,
                    "R_dephased": R_tilde,
                    "tilde_formula_err": tilde_err,
                    "drop_over_D": (R_coh - R_tilde) / D_lower,
                }
            )
    return {
        "records": records,
        "max_drop_over_D": max(r["drop_over_D"] for r in records),
        "all_exact": all(
            abs(r["D_upper"] - r["eps"]) < 1e-12
            and abs(r["D_lower"] - r["eps"]) < 1e-12
            and r["witness_z_diff"] < 1e-12
            and abs(r["R_coherent"] - 2 * r["eps"]) < 1e-12
            and r["tilde_formula_err"] < 1e-12
            for r in records
        ),
    }


# ---------------------------------------------------------------------------
# Test 2. Copy permutation symmetry and the Chebyshev polynomial
# ---------------------------------------------------------------------------


def test_d1_1_characterization_and_chebyshev():
    # Part A: non-diagonal, non-symmetric A_j on n=2, k=2 with D^(2)=0
    # Construct A = 0.25*(Z0^{(1)} Z1^{(2)} - Z1^{(1)} Z0^{(2)})
    #             + 0.25*(X0^{(1)} Y0^{(2)} - Y0^{(1)} X0^{(2)})
    #             + 0.25*(Z0^{(1)} + Z1^{(2)})
    # Swapping the copies reverses the first two terms. Averaging over
    # both orders leaves only the four local Z terms, each weighted by 1/8.
    n, k = 2, 2
    d = 2**n
    Z0 = pauli_on_site(Z2, 0, n)
    Z1 = pauli_on_site(Z2, 1, n)
    X0 = pauli_on_site(X2, 0, n)
    Y0 = pauli_on_site(Y2, 0, n)
    Id = np.eye(d, dtype=np.complex128)

    A = (
        0.15 * (np.kron(Z0, Z1) - np.kron(Z1, Z0))
        + 0.15 * (np.kron(X0, Y0) - np.kron(Y0, X0))
        + 0.15 * (np.kron(Z0, Id) + np.kron(Id, Z1))
    )
    A_norm = float(np.linalg.norm(A, ord=2))
    assert A_norm <= 1.0 + 1e-12

    B = symmetrize_op(dephase_Z(A), d, k)
    S2_A = symmetrize_op(A, d, k)
    S2_equals_B_err = float(np.linalg.norm(S2_A - B, ord=2))

    max_diff_AB = 0.0
    for _ in range(50):
        rho = random_density_matrix(d)
        rho2 = np.kron(rho, rho)
        val_A = float(np.real(np.trace(A @ rho2)))
        val_B = float(np.real(np.trace(B @ rho2)))
        max_diff_AB = max(max_diff_AB, abs(val_A - val_B))

    # Part B: n=1, k=2 Chebyshev counterexample a(z) = 2*z^2 - 1
    # Basis of Sym(Z_span^{\otimes 2}) on n=1:
    # e0(x,y) = 1, e1(x,y) = (x+y)/2, e2(x,y) = x*y
    # Matching polynomial c0 + c1*z + c2*z^2 = 2*z^2 - 1 on z in {-1, 0, 1}
    V = np.array([[1, -1, 1], [1, 0, 0], [1, 1, 1]], dtype=np.float64)
    rhs = np.array([1.0, -1.0, 1.0], dtype=np.float64)
    coeffs = np.linalg.solve(V, rhs)
    det_V = float(np.linalg.det(V))
    vals = {}
    for x, y in product([-1, 1], repeat=2):
        vals[f"({x:+d},{y:+d})"] = float(coeffs[0] + coeffs[1] * (x + y) / 2.0 + coeffs[2] * x * y)
    cheb_norm = max(abs(v) for v in vals.values())

    # Also check k=3, 4, 5 for a(z) = 2*z^2 - 1: min possible value of B(x^(1),...,x^(k))
    higher_k_norms = {}
    for kk in [2, 3, 4, 5]:
        # The symmetric kernel for k copies is
        # B(x1,...,x_k) = -1 + (2 / C(k,2)) * sum_{a<b} x_a x_b
        # Since sum_{a<b} x_a x_b = ((sum x_a)^2 - k)/2, min over x in {-1,1}^k is at |sum x| in {0,1}
        min_val = min(
            -1.0 + (2.0 / (kk * (kk - 1) / 2.0)) * (((sum(tup)) ** 2 - kk) / 2.0)
            for tup in product([-1, 1], repeat=kk)
        )
        higher_k_norms[str(kk)] = float(abs(min_val))

    return {
        "nonsym_coherent_A_norm": A_norm,
        "S2_A_equals_B_err": S2_equals_B_err,
        "max_tr_diff_on_50_random_states": max_diff_AB,
        "chebyshev_det_V": det_V,
        "chebyshev_coeffs": [float(c) for c in coeffs],
        "chebyshev_values": vals,
        "chebyshev_op_norm": cheb_norm,
        "chebyshev_higher_k_norms": higher_k_norms,
    }


# ---------------------------------------------------------------------------
# Test 3. Majority and the multiplexer on basis inputs and correlated states
# ---------------------------------------------------------------------------


def test_d1_2_maj3_vs_mux3():
    X3 = z_eigenvalues_table(3)  # (8, 3)
    maj3 = np.sign(np.sum(X3, axis=1)).astype(np.float64)
    mux3 = 0.5 * (X3[:, 1] + X3[:, 2] + X3[:, 0] * X3[:, 1] - X3[:, 0] * X3[:, 2])

    # Verify Maj_3 = 0.5*(x1+x2+x3 - x1*x2*x3)
    maj3_poly = 0.5 * (X3[:, 0] + X3[:, 1] + X3[:, 2] - X3[:, 0] * X3[:, 1] * X3[:, 2])
    assert np.allclose(maj3, maj3_poly)

    # On repeated basis strings, one or two copies permit degree at
    # most two. The weights below have absolute sum one, give zero for
    # every monomial of degree at most two and give 1/2 for majority.
    # This bounds the maximum approximation error from below by 1/2.
    mu_unconstr = np.zeros(8)
    for idx, x in enumerate(X3):
        s = int(np.sum(x))
        if s == 3:
            mu_unconstr[idx] = -1 / 8
        elif s == -3:
            mu_unconstr[idx] = +1 / 8
        elif s == 1:
            mu_unconstr[idx] = +1 / 8
        elif s == -1:
            mu_unconstr[idx] = -1 / 8
    assert abs(np.sum(np.abs(mu_unconstr)) - 1.0) < 1e-12
    # Evaluate the signed sum for each monomial through degree two.
    deg2_cols = [
        np.ones(8),
        X3[:, 0],
        X3[:, 1],
        X3[:, 2],
        X3[:, 0] * X3[:, 1],
        X3[:, 0] * X3[:, 2],
        X3[:, 1] * X3[:, 2],
    ]
    orth_err_maj_unconstr = max(abs(float(np.dot(mu_unconstr, col))) for col in deg2_cols)
    maj_unconstr_lower = float(np.dot(mu_unconstr, maj3))

    # Taking the odd part preserves the bound |B| <= 1 and cannot
    # increase the error for majority. At degree two or less, this odd
    # part is linear, with sum of absolute coefficients at most one.
    # Its values on (++-), (+-+) and (-++) therefore sum to at most one.
    # Majority sums to three, so the worst error is at least 2/3.
    # The equal-weight average attains this bound.
    B_maj_unconstr = 0.5 * np.sum(X3, axis=1)
    B_maj_phys = (1.0 / 3.0) * np.sum(X3, axis=1)
    maj_unconstr_upper = float(np.max(np.abs(B_maj_unconstr - maj3)))
    maj_phys_upper = float(np.max(np.abs(B_maj_phys - maj3)))

    # Check k=3 B_0 for Maj_3 exhaustively on all 8^3 = 512 basis triples:
    max_B0_maj3 = 0.0
    max_diag_err_maj3 = 0.0
    for x1 in X3:
        for x2 in X3:
            for x3 in X3:
                val = 0.5 * (x1[0] + x2[1] + x3[2] - x1[0] * x2[1] * x3[2])
                max_B0_maj3 = max(max_B0_maj3, abs(val))
                if np.array_equal(x1, x2) and np.array_equal(x2, x3):
                    mval = float(np.sign(np.sum(x1)))
                    max_diag_err_maj3 = max(max_diag_err_maj3, abs(val - mval))

    # All-state distance vs 1-copy U_Maj on correlated states with z=(0,0,0):
    # rho_+ uniform over x with x1*x2*x3 = +1; rho_- uniform over x with x1*x2*x3 = -1
    prod_sign = X3[:, 0] * X3[:, 1] * X3[:, 2]
    p_plus = (prod_sign == 1).astype(np.float64) / 4.0
    p_minus = (prod_sign == -1).astype(np.float64) / 4.0
    assert np.allclose(p_plus @ X3, 0.0) and np.allclose(p_minus @ X3, 0.0)
    tr_A_plus = float(np.dot(p_plus, maj3))
    tr_A_minus = float(np.dot(p_minus, maj3))
    # Any D^(k)=0 channel outputs the same value c on both rho_+ and rho_-,
    # so max(|c - tr_A_plus|, |c - tr_A_minus|) >= |tr_A_plus - tr_A_minus|/2 = 1/2 (in A-units),
    # giving a probability error of at least 1/4 for every copy count.
    all_state_A_error_lower_any_k = 0.5 * abs(tr_A_plus - tr_A_minus)

    # MUX_3 at k=1: dual certificate on the 4 vertices with x2 = -x3:
    # (+,+,-): +1, (-,-,+): +1, (+,-,+): -1, (-,+,-): -1
    mu_mux = np.zeros(8)
    for idx, x in enumerate(X3):
        if x[1] == -x[2]:
            mu_mux[idx] = 0.25 * mux3[idx]
    deg1_cols = [np.ones(8), X3[:, 0], X3[:, 1], X3[:, 2]]
    orth_err_mux = max(abs(float(np.dot(mu_mux, col))) for col in deg1_cols)
    mux_k1_lower = float(np.dot(mu_mux, mux3))
    mux_k1_upper = float(np.max(np.abs(0.5 * (X3[:, 1] + X3[:, 2]) - mux3)))

    # MUX_3 at k=2: explicit 64x64 cross-copy Fredkin gate swapping (2,3) of copy 2 controlled on qubit 1 of copy 1
    # Qubit ordering: [1^(1), 2^(1), 3^(1), 1^(2), 2^(2), 3^(2)] -> indices 0,1,2, 3,4,5
    dim6 = 64
    U_fred = np.zeros((dim6, dim6), dtype=np.complex128)
    for idx, bits in enumerate(product([0, 1], repeat=6)):
        b = list(bits)
        if b[0] == 1:  # control 1^(1) is |1> (Z = -1): swap 2^(2) (idx 4) and 3^(2) (idx 5)
            b[4], b[5] = b[5], b[4]
        out_idx = sum(b[t] * (2 ** (5 - t)) for t in range(6))
        U_fred[out_idx, idx] = 1.0
    assert np.allclose(U_fred.conj().T @ U_fred, np.eye(dim6))
    Z2_c2 = pauli_on_site(Z2, 4, 6)  # qubit 2 of copy 2
    A_fred = U_fred.conj().T @ Z2_c2 @ U_fred
    Z1_c1 = pauli_on_site(Z2, 0, 6)
    Z3_c2 = pauli_on_site(Z2, 5, 6)
    A_expected = 0.5 * (Z2_c2 + Z3_c2 + Z1_c1 @ Z2_c2 - Z1_c1 @ Z3_c2)
    fred_match_err = float(np.linalg.norm(A_fred - A_expected, ord=2))

    # Compare 30 random states with product states having the same Z scores.
    max_D_fred = 0.0
    for _ in range(30):
        rho = random_density_matrix(8)
        z = z_vector_of_state(rho, 3)
        # Construct the product state from the local Z scores.
        sigma = kron_list([0.5 * (I2 + z[i] * Z2) for i in range(3)])
        q_rho = 0.5 * (1.0 - float(np.real(np.trace(A_fred @ np.kron(rho, rho)))))
        q_sig = 0.5 * (1.0 - float(np.real(np.trace(A_fred @ np.kron(sigma, sigma)))))
        max_D_fred = max(max_D_fred, abs(q_rho - q_sig))

    # Check exact R_1, R_2, R_3 for MUX_3:
    # M_{12} = M_{21} = +1/4, M_{13} = M_{31} = -1/4, b = (0, 1/2, 1/2)
    # R_1 = 0 + 2*(1/4 + 1/4) = 1, R_2 = 1/2 + 2*(1/4) = 1, R_3 = 1/2 + 2*(1/4) = 1
    R_mux = []
    for i in range(3):
        best = 0.0
        for x_bar in product([-1, 1], repeat=2):
            x_p = list(x_bar)
            x_p.insert(i, +1)
            x_m = list(x_bar)
            x_m.insert(i, -1)
            val_p = 0.5 * (x_p[1] + x_p[2] + x_p[0] * x_p[1] - x_p[0] * x_p[2])
            val_m = 0.5 * (x_m[1] + x_m[2] + x_m[0] * x_m[1] - x_m[0] * x_m[2])
            best = max(best, 0.5 * abs(val_p - val_m))
        R_mux.append(best)

    return {
        "maj3_k12_unconstr_lower": maj_unconstr_lower,
        "maj3_k12_unconstr_upper": maj_unconstr_upper,
        "maj3_k12_dual_orth_err": orth_err_maj_unconstr,
        "maj3_k12_phys_upper": maj_phys_upper,
        "maj3_k3_B0_norm": max_B0_maj3,
        "maj3_k3_diag_err": max_diag_err_maj3,
        "maj3_all_state_A_error_lower_any_k": all_state_A_error_lower_any_k,
        "mux3_k1_dual_orth_err": orth_err_mux,
        "mux3_k1_lower": mux_k1_lower,
        "mux3_k1_upper": mux_k1_upper,
        "mux3_k2_fredkin_match_err": fred_match_err,
        "mux3_k2_max_D_sample": max_D_fred,
        "mux3_k2_responses": R_mux,
    }


# ---------------------------------------------------------------------------
# Test 4. Two-copy response bounds and explicit switching examples
# ---------------------------------------------------------------------------


def exact_E_r(r):
    total = 0
    for k in range(r + 1):
        # k entries are +1, r-k entries are -1 -> sum = 2k - r
        total += math.comb(r, k) * abs(2 * k - r)
    return Fraction(total, 2**r)


def test_d1_2_k2_results():
    # 1. Exact E_r table
    E_table = {}
    for r in range(1, 13):
        er = exact_E_r(r)
        E_table[str(r)] = {
            "E_r": str(er),
            "E_r_float": float(er),
            "bound_2_over_E_r": str(Fraction(2, 1) / er),
            "bound_float": float(Fraction(2, 1) / er),
        }

    # 2. Check R_i = |b_i| + 2 sum_{l!=i} |M_il| and the Jensen bound
    # on random two-copy channels.
    max_resp_err = 0.0
    max_jensen_violation = 0.0
    n_test = 4
    X4 = z_eigenvalues_table(n_test).astype(np.float64)
    for _ in range(50):
        b0 = rng.standard_normal()
        b = rng.standard_normal(n_test)
        G = rng.standard_normal((n_test, n_test))
        M = 0.5 * (G + G.T)  # Keep the diagonal of M.
        # Evaluate B(x,y) on all 16x16 pairs
        B_mat = b0 + 0.5 * (X4 @ b)[:, None] + 0.5 * (X4 @ b)[None, :] + X4 @ M @ X4.T
        norm_B = float(np.max(np.abs(B_mat)))
        b0, b, M = b0 / norm_B, b / norm_B, M / norm_B

        # Formula responses
        R_formula = np.array(
            [abs(b[i]) + 2.0 * np.sum(np.abs(np.delete(M[i], i))) for i in range(n_test)]
        )
        # Direct maximization over cube + random continuous z_bar in [-1,1]^{n-1}
        R_direct = np.zeros(n_test)
        for i in range(n_test):
            # Test all cube contexts and 40 random continuous contexts
            contexts = list(product([-1.0, 1.0], repeat=n_test - 1))
            for _ in range(40):
                contexts.append(tuple(rng.uniform(-1.0, 1.0, size=n_test - 1)))
            best = 0.0
            for ctx in contexts:
                zp = np.insert(np.array(ctx), i, +1.0)
                zm = np.insert(np.array(ctx), i, -1.0)
                ap = b0 + b @ zp + zp @ M @ zp
                am = b0 + b @ zm + zm @ M @ zm
                best = max(best, 0.5 * abs(ap - am))
            R_direct[i] = best
        max_resp_err = max(max_resp_err, float(np.max(np.abs(R_formula - R_direct))))

        # Check Jensen for every subset size r=1..n_test
        R_sorted = np.sort(R_formula)[::-1]
        for r in range(1, n_test + 1):
            lhs = float(np.mean(R_sorted[:r]))
            rhs = float(Fraction(2, 1) / exact_E_r(r))
            max_jensen_violation = max(max_jensen_violation, lhs - rhs)

    # 3. Sylvester Hadamard asymptotic witness M = r^{-3/2} H_r
    sylv_records = []
    for q in [1, 2, 3, 4]:
        r = 2**q
        H = sylvester_hadamard(q).astype(np.float64)
        assert np.allclose(H, H.T)
        M = H / (r**1.5)
        op2 = float(np.linalg.norm(H, ord=2))
        if r <= 8:
            Xr = z_eigenvalues_table(r).astype(np.float64)
            B_inf = float(np.max(np.abs(Xr @ M @ Xr.T)))
        else:
            B_inf = None  # bounded by ||M||_2 * r = 1
        R_i = 2.0 * (r - 1) / (r**1.5)
        jensen_rhs = float(Fraction(2, 1) / exact_E_r(r))
        sylv_records.append(
            {
                "r": r,
                "H_2_to_2": op2,
                "exact_B_inf": B_inf,
                "R_r": R_i,
                "jensen_2_over_E_r": jensen_rhs,
                "ratio_bound_over_witness": jensen_rhs / R_i,
            }
        )

    # 4. Explicit 256x256 unitary matrix U_2 for f_4 (n=4, k=2)
    # U_2 = CNOT_{2^(2) -> 1^(1)} * Fredkin_{3^(2); 1^(1), 4^(1)} * CNOT_{2^(2) -> 3^(2)}
    # Qubits: [1^(1), 2^(1), 3^(1), 4^(1), 1^(2), 2^(2), 3^(2), 4^(2)] -> indices 0..7
    # 1^(1)=0, 4^(1)=3, 2^(2)=5, 3^(2)=6
    dim8 = 256

    def build_perm_unitary(transform_fn):
        U = np.zeros((dim8, dim8), dtype=np.complex128)
        for idx, bits in enumerate(product([0, 1], repeat=8)):
            b = list(bits)
            transform_fn(b)
            out_idx = sum(b[t] * (2 ** (7 - t)) for t in range(8))
            U[out_idx, idx] = 1.0
        return U

    def g1(b):  # CNOT_{2^(2) -> 3^(2)}
        if b[5] == 1:
            b[6] ^= 1

    def g2(b):  # Fredkin_{3^(2); 1^(1), 4^(1)}
        if b[6] == 1:
            b[0], b[3] = b[3], b[0]

    def g3(b):  # CNOT_{2^(2) -> 1^(1)}
        if b[5] == 1:
            b[0] ^= 1

    G1 = build_perm_unitary(g1)
    G2 = build_perm_unitary(g2)
    G3 = build_perm_unitary(g3)
    U2 = G3 @ G2 @ G1
    assert np.allclose(U2.conj().T @ U2, np.eye(dim8))

    Z1_1 = pauli_on_site(Z2, 0, 8)
    Z4_1 = pauli_on_site(Z2, 3, 8)
    Z2_2 = pauli_on_site(Z2, 5, 8)
    Z3_2 = pauli_on_site(Z2, 6, 8)

    A_U2 = U2.conj().T @ Z1_1 @ U2
    A_U2_expected = Z1_1 @ (0.5 * (Z2_2 + Z3_2)) + Z4_1 @ (0.5 * (Z2_2 - Z3_2))
    U2_match_err = float(np.linalg.norm(A_U2 - A_U2_expected, ord=2))

    # Check diagonal values f_4(x) on {-1,1}^4 and responses
    f4_vals = []
    for x in X4:
        f4_vals.append(float(x[0] * 0.5 * (x[1] + x[2]) + x[3] * 0.5 * (x[1] - x[2])))
    f4_is_boolean = all(abs(abs(v) - 1.0) < 1e-12 for v in f4_vals)

    # Compare 20 four-qubit states with product states having the same Z scores.
    max_D_U2 = 0.0
    for _ in range(20):
        rho = random_density_matrix(16)
        z = z_vector_of_state(rho, 4)
        sigma = kron_list([0.5 * (I2 + z[i] * Z2) for i in range(4)])
        q_rho = 0.5 * (1.0 - float(np.real(np.trace(A_U2 @ np.kron(rho, rho)))))
        q_sig = 0.5 * (1.0 - float(np.real(np.trace(A_U2 @ np.kron(sigma, sigma)))))
        max_D_U2 = max(max_D_U2, abs(q_rho - q_sig))

    R_U2 = []
    for i in range(4):
        best = 0.0
        for ctx in product([-1.0, 1.0], repeat=3):
            xp = np.insert(np.array(ctx), i, +1.0)
            xm = np.insert(np.array(ctx), i, -1.0)
            vp = xp[0] * 0.5 * (xp[1] + xp[2]) + xp[3] * 0.5 * (xp[1] - xp[2])
            vm = xm[0] * 0.5 * (xm[1] + xm[2]) + xm[3] * 0.5 * (xm[1] - xm[2])
            best = max(best, 0.5 * abs(vp - vm))
        R_U2.append(best)

    # 5. M_5 dissipative witness (exhaustive over all 32x32 = 1024 pairs)
    M5 = (
        np.array(
            [
                [0, 1, 1, 1, 1],
                [1, 0, 1, 1, -1],
                [1, 1, 0, -1, 1],
                [1, 1, -1, 0, -1],
                [1, -1, 1, -1, 0],
            ],
            dtype=np.float64,
        )
        / 8.0
    )
    assert np.allclose(M5, M5.T)
    X5 = z_eigenvalues_table(5).astype(np.float64)
    B5 = X5 @ M5 @ X5.T
    M5_max_abs = float(np.max(np.abs(B5)))
    diag_M5 = np.diag(B5)
    unique_diag = sorted(set(round(float(v), 12) for v in diag_M5))
    diag_counts = {str(u): int(np.sum(np.isclose(diag_M5, u))) for u in unique_diag}
    R_M5 = [float(2.0 * np.sum(np.abs(M5[i]))) for i in range(5)]

    # 6. Use the Walsh transform to count relevant variables and compute
    # their influences for all four-bit functions of degree at most two.
    H16 = sylvester_hadamard(4).astype(np.float64)  # rows indexed by subsets S in 0..15
    popcount4 = np.array([bin(s).count("1") for s in range(16)])
    high_deg_mask = popcount4 > 2
    deg2_bool_count = 0
    deg2_max_rel_vars = 0
    deg2_min_nonzero_inf = 1.0
    deg2_max_total_inf = 0.0
    # Each row represents one of 65,536 possible truth tables.
    ints = np.arange(65536, dtype=np.uint32)[:, None]
    bits16 = ((ints >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
    F_all = 1.0 - 2.0 * bits16  # (65536, 16) in {-1, +1}
    F_hat = (F_all @ H16.T) / 16.0  # Fourier coefficients (65536, 16)
    is_deg2 = np.all(np.abs(F_hat[:, high_deg_mask]) < 1e-12, axis=1)
    F_deg2_hat = F_hat[is_deg2]
    deg2_bool_count = int(F_deg2_hat.shape[0])
    # For each variable i in 0..3, Inf_i(f) = sum_{S containing i} f_hat(S)^2
    var_masks = [np.array([(s >> (3 - i)) & 1 for s in range(16)], dtype=bool) for i in range(4)]
    infs = np.stack(
        [np.sum(F_deg2_hat[:, m] ** 2, axis=1) for m in var_masks], axis=1
    )  # (N_deg2, 4)
    rel_counts = np.sum(infs > 1e-12, axis=1)
    deg2_max_rel_vars = int(np.max(rel_counts))
    nonzero_infs = infs[infs > 1e-12]
    deg2_min_nonzero_inf = float(np.min(nonzero_infs))
    deg2_max_total_inf = float(np.max(np.sum(infs, axis=1)))
    deg2_count_4rel = int(np.sum(rel_counts == 4))

    # Verify k=2 ancilla-free unitary rank obstruction on M5:
    # rank(I_+ - B_+^2) - rank(I_- - B_-^2) = #{x : |B(x,x)| < 1}
    # Diagonal entries of B5: diag_M5; off-diagonal unordered pairs {x < y}:
    off_pairs = B5[np.triu_indices(32, k=1)]
    rank_sym_M5 = int(
        np.sum(np.abs(diag_M5) < 1.0 - 1e-12) + np.sum(np.abs(off_pairs) < 1.0 - 1e-12)
    )
    rank_alt_M5 = int(np.sum(np.abs(off_pairs) < 1.0 - 1e-12))
    M5_unitary_rank_obstruction = rank_sym_M5 - rank_alt_M5

    return {
        "E_r_table": E_table,
        "random_k2_max_resp_formula_err": max_resp_err,
        "random_k2_max_jensen_violation": max_jensen_violation,
        "sylvester_records": sylv_records,
        "U2_match_err": U2_match_err,
        "U2_f4_is_boolean": f4_is_boolean,
        "U2_max_D_sample": max_D_U2,
        "U2_responses": R_U2,
        "M5_symmetric": bool(np.allclose(M5, M5.T)),
        "M5_max_abs_B": M5_max_abs,
        "M5_diag_unique_values": unique_diag,
        "M5_diag_counts": diag_counts,
        "M5_responses": R_M5,
        "M5_unitary_rank_obstruction": M5_unitary_rank_obstruction,
        "exhaustive_n4_deg2_bool": {
            "total_deg2_boolean_functions": deg2_bool_count,
            "max_relevant_vars": deg2_max_rel_vars,
            "count_with_4_relevant_vars": deg2_count_4rel,
            "min_nonzero_influence": deg2_min_nonzero_inf,
            "max_total_influence": deg2_max_total_inf,
        },
    }


# ---------------------------------------------------------------------------
# Test 5. Three-copy examples, switching contexts and projective readout
# ---------------------------------------------------------------------------


def test_d1_2_k3_and_unitary_dilation():
    # 1. A variable absent from the Boolean restriction can still affect
    # the response when another input is mixed.
    # B_0 = x1^(1)*(1 + x1^(2)*x1^(3))/2 + x2^(1)*(1 - x1^(2)*x1^(3))/2
    X2_tbl = z_eigenvalues_table(2).astype(np.float64)
    max_B0_irr = 0.0
    max_diag_diff_x1 = 0.0
    for x1 in X2_tbl:
        for x2 in X2_tbl:
            for x3 in X2_tbl:
                val = 0.5 * x1[0] * (1.0 + x2[0] * x3[0]) + 0.5 * x1[1] * (1.0 - x2[0] * x3[0])
                max_B0_irr = max(max_B0_irr, abs(val))
                if np.array_equal(x1, x2) and np.array_equal(x2, x3):
                    max_diag_diff_x1 = max(max_diag_diff_x1, abs(val - x1[0]))
    # On z = (z1, z2): a(z1, z2) = z1*(1+z1^2)/2 + z2*(1-z1^2)/2
    # At z1 = 0 the two settings of z2 give +1/2 and -1/2 in sign units.
    # The corresponding difference in probabilities is 1/2.
    R2_irrelevant = 0.5 * abs(0.5 - (-0.5))

    # 2. Recursive Fredkin multiplexing at k=3 (9 variables):
    # g_3(s, x1..x4, y1..y4) = ((1+s)/2)*f4(x) + ((1-s)/2)*f4(y)
    # Exhaustive check on all 2^9 = 512 inputs
    X9 = z_eigenvalues_table(9).astype(np.float64)
    s = X9[:, 0]
    x = X9[:, 1:5]
    y = X9[:, 5:9]
    f4_x = x[:, 0] * 0.5 * (x[:, 1] + x[:, 2]) + x[:, 3] * 0.5 * (x[:, 1] - x[:, 2])
    f4_y = y[:, 0] * 0.5 * (y[:, 1] + y[:, 2]) + y[:, 3] * 0.5 * (y[:, 1] - y[:, 2])
    g3 = 0.5 * (1.0 + s) * f4_x + 0.5 * (1.0 - s) * f4_y
    g3_is_boolean = bool(np.all(np.isclose(np.abs(g3), 1.0)))
    # Check all 9 variables have unit response on cube
    R_g3 = []
    for i in range(9):
        # Flip coordinate i by XORing index with 2^(8-i)
        partner = np.arange(512) ^ (1 << (8 - i))
        R_g3.append(float(np.max(0.5 * np.abs(g3 - g3[partner]))))

    # 3. Hadamard-Parseval at k=3 for m = 2, 4, 8, 16:
    hp_records = []
    for q in [1, 2, 3, 4]:
        m = 2**q
        H = sylvester_hadamard(q).astype(np.float64)  # rows are v_i
        # For each pair of contexts choose the first-copy signs to maximise
        # max_{x^(1)} |B_0| = (1/m^2) * sum_i |(v_i . w^(2)) (v_i . w^(3))|
        if m <= 8:
            Wm = z_eigenvalues_table(m).astype(np.float64)  # (2^m, m)
            HW = np.abs(Wm @ H.T)  # (2^m, m), entry (a, i) = |v_i . w_a|
            # Max over all pairs (a, b) of (HW @ HW.T) / m^2
            B0_max = float(np.max((HW @ HW.T) / (m**2)))
            parseval_err = float(np.max(np.abs(np.sum(HW**2, axis=1) - m**2)))
        else:
            # For m=16, evaluate the norm on a sample of 500 contexts.
            W_samp = rng.choice([-1.0, 1.0], size=(500, m))
            HW = np.abs(W_samp @ H.T)
            B0_max = float(np.max((HW @ HW.T) / (m**2)))
            parseval_err = float(np.max(np.abs(np.sum(HW**2, axis=1) - m**2)))

        # Check that each row v_i selects the matching input x_i.
        max_ctx_err = 0.0
        for i in range(m):
            w = H[i]
            weights = ((H @ w) ** 2) / (m**2)  # Compare with the i-th unit vector.
            expected = np.zeros(m)
            expected[i] = 1.0
            max_ctx_err = max(max_ctx_err, float(np.max(np.abs(weights - expected))))

        hp_records.append(
            {
                "m": m,
                "n": 2 * m,
                "B0_norm_check": B0_max,
                "parseval_err": parseval_err,
                "context_switch_err": max_ctx_err,
                "num_unit_responses_guaranteed": m,
            }
        )

    # 4. A projective readout on three copies can yield a fractional
    # sign expectation even on a repeated basis string. Here the desired
    # copy average is B = (Z_0^(1) + Z_0^(2) + Z_0^(3))/6, giving x_0/2.
    # Construct a 64 by 64 traceless reflection without extra qubits.
    # Test the matrix identities and compare 30 random states per example.
    n_u, k_u = 2, 3
    d_u = 4
    dim_u = d_u**k_u  # 64
    Z0_2 = pauli_on_site(Z2, 0, 2)
    I4 = np.eye(4, dtype=np.complex128)
    B_nonbool = (1.0 / 6.0) * (
        kron_list([Z0_2, I4, I4]) + kron_list([I4, Z0_2, I4]) + kron_list([I4, I4, Z0_2])
    )
    B_diag = np.real(np.diag(B_nonbool))

    # Build orthonormal bases for the three S_3 isotypic subspaces on (C^4)^{\otimes 3}:
    # Projectors: P_sym = (1/6) sum P_pi, P_alt = (1/6) sum sgn(pi) P_pi, P_std = I - P_sym - P_alt
    perms3 = list(permutations(range(3)))

    def perm_sign(p):
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
        return -1.0 if (inv % 2 == 1) else 1.0

    P_mats = {p: copy_perm_matrix(d_u, p) for p in perms3}
    P_sym = sum(P_mats[p] for p in perms3) / 6.0
    P_alt = sum(perm_sign(p) * P_mats[p] for p in perms3) / 6.0
    P_std = np.eye(dim_u, dtype=np.complex128) - P_sym - P_alt

    # Split the standard sector by the eigenvalue of swap(0,1).
    # The two projectors select eigenvalues +1 and -1. The off-diagonal
    # block of swap(0,2), scaled by 2/sqrt(3), maps between these spaces.
    P_swap01 = P_mats[(1, 0, 2)]
    P_swap02 = P_mats[(2, 1, 0)]
    P_std_0 = P_std @ (0.5 * (np.eye(dim_u) + P_swap01))
    P_std_1 = P_std @ (0.5 * (np.eye(dim_u) - P_swap01))
    J_01 = (2.0 / math.sqrt(3.0)) * (P_std_1 @ P_swap02 @ P_std_0)

    # Check that J_01 maps the two subspaces isometrically and commutes with B.
    assert np.allclose(J_01.conj().T @ J_01, P_std_0)
    assert np.allclose(J_01 @ J_01.conj().T, P_std_1)
    assert np.allclose(J_01 @ B_nonbool, B_nonbool @ J_01)

    # Construct a reflection for each of the two kernels tested here.
    def build_and_verify_k3_dilation(B_op):
        B_d = np.real(np.diag(B_op))

        def eigvecs_in_subspace(P_sub, lam_val):
            mask = np.isclose(B_d, lam_val, atol=1e-9)
            E_lam = np.diag(mask.astype(np.float64))
            M_proj = P_sub @ E_lam @ P_sub
            vals, vecs = np.linalg.eigh(M_proj)
            return vecs[:, vals > 0.5]

        # Group numerically equal positive eigenvalues below one.
        pos_lams = []
        for v in sorted(B_d):
            if 1e-9 < v < 1.0 - 1e-9:
                if not pos_lams or abs(v - pos_lams[-1]) > 1e-7:
                    pos_lams.append(float(np.mean(B_d[np.isclose(B_d, v, atol=1e-9)])))

        C_mat = np.zeros((dim_u, dim_u), dtype=np.complex128)
        stats = {}

        # Pair each positive eigenvalue below one with its negative.
        for lam in pos_lams:
            U_sym_p = eigvecs_in_subspace(P_sym, +lam)
            U_sym_m = eigvecs_in_subspace(P_sym, -lam)
            U_alt_p = eigvecs_in_subspace(P_alt, +lam)
            U_alt_m = eigvecs_in_subspace(P_alt, -lam)
            V0_p = eigvecs_in_subspace(P_std_0, +lam)
            V0_m = eigvecs_in_subspace(P_std_0, -lam)
            V1_p = J_01 @ V0_p
            V1_m = J_01 @ V0_m

            a_l, b_l, c_l = U_sym_p.shape[1], U_alt_p.shape[1], V0_p.shape[1]
            assert a_l == U_sym_m.shape[1] and b_l == U_alt_m.shape[1] and c_l == V0_m.shape[1]
            r_l = a_l - b_l
            assert 0 <= r_l <= 2 * c_l
            stats[f"{lam:.6f}"] = {"a": a_l, "b": b_l, "c": c_l, "r_a_minus_b": r_l, "2c": 2 * c_l}

            w = math.sqrt(1.0 - lam * lam)
            for j in range(b_l):
                C_mat += w * (
                    np.outer(U_sym_p[:, j], U_alt_m[:, j].conj())
                    + np.outer(U_alt_m[:, j], U_sym_p[:, j].conj())
                )
                C_mat += w * (
                    np.outer(U_sym_m[:, j], U_alt_p[:, j].conj())
                    + np.outer(U_alt_p[:, j], U_sym_m[:, j].conj())
                )
            std_m_list = [V0_m[:, j] for j in range(c_l)] + [V1_m[:, j] for j in range(c_l)]
            std_p_list = [V1_p[:, j] for j in range(c_l)] + [V0_p[:, j] for j in range(c_l)]
            for k_idx in range(r_l):
                up = U_sym_p[:, b_l + k_idx]
                um = U_sym_m[:, b_l + k_idx]
                wm = std_m_list[k_idx]
                wp = std_p_list[k_idx]
                C_mat += w * (np.outer(up, wm.conj()) + np.outer(wm, up.conj()))
                C_mat += w * (np.outer(um, wp.conj()) + np.outer(wp, um.conj()))
            for k_idx in range(r_l, 2 * c_l):
                wp = std_p_list[k_idx]
                wm = std_m_list[k_idx]
                C_mat += w * (np.outer(wp, wm.conj()) + np.outer(wm, wp.conj()))

        # Handle lambda = 0 eigenspace if present
        if np.any(np.isclose(B_d, 0.0, atol=1e-9)):
            U_sym_0 = eigvecs_in_subspace(P_sym, 0.0)
            U_alt_0 = eigvecs_in_subspace(P_alt, 0.0)
            V0_0 = eigvecs_in_subspace(P_std_0, 0.0)
            V1_0 = J_01 @ V0_0
            a0, b0, c0 = U_sym_0.shape[1], U_alt_0.shape[1], V0_0.shape[1]
            r0 = a0 - b0
            assert r0 >= 0 and r0 % 2 == 0 and r0 <= 2 * c0
            s0 = r0 // 2
            stats["0.000000"] = {"a": a0, "b": b0, "c": c0, "r_a_minus_b": r0, "2c": 2 * c0}
            for j in range(b0):
                C_mat += np.outer(U_sym_0[:, j], U_alt_0[:, j].conj()) + np.outer(
                    U_alt_0[:, j], U_sym_0[:, j].conj()
                )
            for j in range(s0):
                u1 = U_sym_0[:, b0 + j]
                u2 = U_sym_0[:, b0 + s0 + j]
                C_mat += np.outer(u1, V0_0[:, j].conj()) + np.outer(V0_0[:, j], u1.conj())
                C_mat += np.outer(u2, V1_0[:, j].conj()) + np.outer(V1_0[:, j], u2.conj())
            for j in range(s0, c0):
                C_mat += np.outer(V0_0[:, j], V1_0[:, j].conj()) + np.outer(
                    V1_0[:, j], V0_0[:, j].conj()
                )

        A_dil = B_op + C_mat
        h_err = float(np.linalg.norm(A_dil - A_dil.conj().T, ord=2))
        r_err = float(np.linalg.norm(A_dil @ A_dil - np.eye(dim_u), ord=2))
        t_val = float(abs(np.trace(A_dil)))
        s_err = float(np.linalg.norm(symmetrize_op(A_dil, d_u, k_u) - B_op, ord=2))
        m_D = 0.0
        m_B = 0.0
        for _ in range(30):
            rho = random_density_matrix(d_u)
            z = z_vector_of_state(rho, 2)
            sigma = kron_list([0.5 * (I2 + z[i] * Z2) for i in range(2)])
            vAr = float(np.real(np.trace(A_dil @ kron_power(rho, 3))))
            vAs = float(np.real(np.trace(A_dil @ kron_power(sigma, 3))))
            vBr = float(np.real(np.trace(B_op @ kron_power(rho, 3))))
            m_D = max(m_D, 0.5 * abs(vAr - vAs))
            m_B = max(m_B, abs(vAr - vBr))
        return {
            "diagonal_values_of_B": sorted(set(round(float(v), 9) for v in B_d)),
            "sector_stats": stats,
            "herm_err": h_err,
            "reflection_err_A2_minus_I": r_err,
            "trace_A": t_val,
            "S3_A_minus_B_err": s_err,
            "max_D3_on_30_random_coherent_states": m_D,
            "max_tr_A_minus_B_on_30_states": m_B,
        }

    dil_res_no_zero = build_and_verify_k3_dilation(B_nonbool)

    # The second kernel also tests the zero eigenspace.
    # B0 = x0^(1) * ((x0^(2)+x1^(2))/2) * ((x0^(3)+x1^(3))/2) -> a(x) = x0 * ((x0+x1)/2)^2 in {-1, 0, +1}
    Z1_2 = pauli_on_site(Z2, 1, 2)
    P_half = 0.5 * (Z0_2 + Z1_2)
    B0_with_zero = kron_list([Z0_2, P_half, P_half])
    B_with_zero = symmetrize_op(B0_with_zero, d_u, k_u)
    dil_res_with_zero = build_and_verify_k3_dilation(B_with_zero)

    # 5. The m=4 Hadamard example uses eight qubits per copy and no
    # spectators. Count the eigenvalue multiplicities needed to check
    # 2*c_lam >= a_lam - b_lam and even parity at zero.
    H4 = sylvester_hadamard(2).astype(np.int64)  # 4x4
    W4 = z_eigenvalues_table(4).astype(np.int64)  # 16x4
    X4_int = W4  # 16x4
    # Precompute V = W4 @ H4.T (16x4), values in {-4,-2,0,2,4}
    VW = W4 @ H4.T  # (16, 4)
    # For any pair (w2, w3), vector P[w2, w3, i] = VW[w2, i] * VW[w3, i]
    # Then B0((x1,w1),(x2,w2),(x3,w3)) = (1/16) * (x1 . P[w2,w3])
    # Group all 256 states u = (x_idx, w_idx)
    # Compute 16*B0[x1, w2, w3] = X4_int @ (VW[w2]*VW[w3]) -> shape (16, 16, 16)
    P_pair = VW[:, None, :] * VW[None, :, :]  # (16, 16, 4)
    B0_tbl = np.einsum("ai,bci->abc", X4_int, P_pair)  # integers in [-16, 16], shape (16,16,16)
    # Now 48 * B(u1, u2, u3) = B0_tbl[x1, w2, w3] + B0_tbl[x2, w1, w3] + B0_tbl[x3, w1, w2]
    # Group unordered triples by whether three, two or no entries coincide.
    diag_counts_m4 = {}
    pair_counts_m4 = {}
    dist_counts_m4 = {}

    # Diagonal: u1=u2=u3=(x,w) -> 48*B = 3 * B0_tbl[x, w, w]
    diag_vals = 3 * B0_tbl[:, np.arange(16), np.arange(16)].ravel()
    for v, cnt in zip(*np.unique(diag_vals, return_counts=True)):
        diag_counts_m4[int(v)] = int(cnt)

    # Distinct & pair counts via fast loop over u1 <= u2 <= u3 (256 states -> ~2.8M ops in vectorized chunks)
    # State index u = 16*x + w
    u_x = np.repeat(np.arange(16), 16)
    u_w = np.tile(np.arange(16), 16)
    all_pair_vals = []
    # For pair {u, u, v} with u != v: 48*B = 2*B0_tbl[xu, wu, wv] + B0_tbl[xv, wu, wu]
    for u in range(256):
        xu, wu = u_x[u], u_w[u]
        vals = 2 * B0_tbl[xu, wu, u_w] + B0_tbl[u_x, wu, wu]
        vals = np.delete(vals, u)
        all_pair_vals.append(vals)
    all_pair_vals = np.concatenate(all_pair_vals)
    for v, cnt in zip(*np.unique(all_pair_vals, return_counts=True)):
        pair_counts_m4[int(v)] = int(cnt)

    # For three distinct states require u1 < u2 < u3. The possible
    # integer numerators range from -48 to 48, so bin index 48 means zero.
    dist_hist = np.zeros(97, dtype=np.int64)
    for u1 in range(256):
        x1, w1 = u_x[u1], u_w[u1]
        # u2 from u1+1..254, u3 from u2+1..255
        if u1 + 2 >= 256:
            break
        u2s = np.arange(u1 + 1, 256)
        x2s, w2s = u_x[u2s], u_w[u2s]
        # Build 2D matrix for (i, j) with i < j in u2s:
        # 48*B(u1, u2, u3) = B0[x1, w2, w3] + B0[x2, w1, w3] + B0[x3, w1, w2]
        m_len = len(u2s)
        M1 = B0_tbl[x1][np.ix_(w2s, w2s)]
        M2 = B0_tbl[:, w1, :][np.ix_(x2s, w2s)]
        M3 = M2.T
        S = M1 + M2 + M3
        tri_vals = S[np.triu_indices(m_len, k=1)]
        dist_hist += np.bincount(tri_vals + 48, minlength=97)

    for idx_v in range(97):
        if dist_hist[idx_v] > 0:
            dist_counts_m4[idx_v - 48] = int(dist_hist[idx_v])

    # For |lambda| < 1, each orbit contributes to the symmetric
    # multiplicity a. Only triples of distinct entries contribute to
    # the antisymmetric multiplicity b. The standard multiplicity c
    # counts pairs once and triples of distinct entries twice.
    hp_m4_dilation_check = {}
    hp_m4_all_pass_0spec = True
    for v_int in sorted(set(diag_counts_m4) | set(pair_counts_m4) | set(dist_counts_m4)):
        if abs(v_int) == 48:
            continue  # |lambda| = 1 needs no coupling
        dc = diag_counts_m4.get(v_int, 0)
        pc = pair_counts_m4.get(v_int, 0)
        tc = dist_counts_m4.get(v_int, 0)
        a_l = dc + pc + tc
        b_l = tc
        c_l = pc + 2 * tc
        r_l = a_l - b_l
        ok = (r_l <= 2 * c_l) and ((v_int != 0) or (r_l % 2 == 0))
        if not ok:
            hp_m4_all_pass_0spec = False
        if dc > 0 or v_int == 0:
            hp_m4_dilation_check[f"{v_int}/48"] = {
                "diag": dc,
                "pair": pc,
                "dist": tc,
                "a_minus_b": r_l,
                "2c": 2 * c_l,
                "passes_0spec": ok,
            }

    return {
        "irrelevant_var_k3_B0_norm": max_B0_irr,
        "irrelevant_var_k3_diag_diff_from_x1": max_diag_diff_x1,
        "irrelevant_var_k3_R2_at_mixed_tau": R2_irrelevant,
        "recursive_fredkin_k3_is_boolean": g3_is_boolean,
        "recursive_fredkin_k3_responses": R_g3,
        "hadamard_parseval_records": hp_records,
        "explicit_k3_unitary_dilation_n2_no_zero": dil_res_no_zero,
        "explicit_k3_unitary_dilation_n2_with_zero": dil_res_with_zero,
        "hp_m4_0spec_all_eigenvalues_pass_dilation": hp_m4_all_pass_0spec,
        "hp_m4_0spec_diag_eigenvalue_summary": hp_m4_dilation_check,
    }


def main():
    t0 = time.perf_counter()
    results = {
        "test1_robust_dequantization": test_d1_1_robust_dequantization(),
        "test2_characterization_and_chebyshev": test_d1_1_characterization_and_chebyshev(),
        "test3_maj3_vs_mux3": test_d1_2_maj3_vs_mux3(),
        "test4_k2_results": test_d1_2_k2_results(),
        "test5_k3_and_unitary_dilation": test_d1_2_k3_and_unitary_dilation(),
    }
    elapsed = time.perf_counter() - t0
    results["elapsed_seconds"] = round(elapsed, 4)

    out_path = output_file()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"All checks finished in {elapsed:.3f}s. Saved to {out_path}")
    print(
        json.dumps(
            {
                "test1_all_exact": results["test1_robust_dequantization"]["all_exact"],
                "test1_max_drop_over_D": results["test1_robust_dequantization"]["max_drop_over_D"],
                "test2_S2_A_equals_B_err": results["test2_characterization_and_chebyshev"][
                    "S2_A_equals_B_err"
                ],
                "test2_chebyshev_op_norm": results["test2_characterization_and_chebyshev"][
                    "chebyshev_op_norm"
                ],
                "test3_maj3_unconstr": (
                    results["test3_maj3_vs_mux3"]["maj3_k12_unconstr_lower"],
                    results["test3_maj3_vs_mux3"]["maj3_k12_unconstr_upper"],
                ),
                "test3_maj3_phys": results["test3_maj3_vs_mux3"]["maj3_k12_phys_upper"],
                "test3_mux3_k1": (
                    results["test3_maj3_vs_mux3"]["mux3_k1_lower"],
                    results["test3_maj3_vs_mux3"]["mux3_k1_upper"],
                ),
                "test3_mux3_fred_err": results["test3_maj3_vs_mux3"]["mux3_k2_fredkin_match_err"],
                "test4_U2_match_err": results["test4_k2_results"]["U2_match_err"],
                "test4_U2_responses": results["test4_k2_results"]["U2_responses"],
                "test4_M5_max_abs_B": results["test4_k2_results"]["M5_max_abs_B"],
                "test4_M5_diag_counts": results["test4_k2_results"]["M5_diag_counts"],
                "test4_M5_responses": results["test4_k2_results"]["M5_responses"],
                "test4_M5_unitary_rank_obstruction": results["test4_k2_results"][
                    "M5_unitary_rank_obstruction"
                ],
                "test4_exhaustive_n4_deg2_bool": results["test4_k2_results"][
                    "exhaustive_n4_deg2_bool"
                ],
                "test5_irrel_R2": results["test5_k3_and_unitary_dilation"][
                    "irrelevant_var_k3_R2_at_mixed_tau"
                ],
                "test5_rec_fredkin_responses": results["test5_k3_and_unitary_dilation"][
                    "recursive_fredkin_k3_responses"
                ],
                "test5_explicit_k3_unitary_dilation_n2_no_zero": results[
                    "test5_k3_and_unitary_dilation"
                ]["explicit_k3_unitary_dilation_n2_no_zero"],
                "test5_explicit_k3_unitary_dilation_n2_with_zero": results[
                    "test5_k3_and_unitary_dilation"
                ]["explicit_k3_unitary_dilation_n2_with_zero"],
                "test5_hp_m4_0spec_passes": results["test5_k3_and_unitary_dilation"][
                    "hp_m4_0spec_all_eigenvalues_pass_dilation"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
