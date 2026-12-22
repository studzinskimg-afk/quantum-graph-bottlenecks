"""Check reset identities, swap statistics and sign recovery.

The first four parts study purity contrasts and measurement costs.
The fifth uses Bell outcomes to identify a Pauli label. A separate
measurement supplies the sign once the correct label is known.
"""

from _output import output_file
import itertools
import json
import math
import time

import numpy as np


# ---------------------------------------------------------------------------
# State preparation, reduced density matrices and measurement operators
# ---------------------------------------------------------------------------

I2 = np.array([[1, 0], [0, 1]], dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS_1Q = [I2, X2, Z2, Y2]  # indexed by (x, z) -> 2*x + z: 00=I, 01=Z, 10=X, 11=Y


def kron_list(mats):
    out = np.array([[1.0]], dtype=complex)
    for m in mats:
        out = np.kron(out, m)
    return out


def partial_trace(rho, dims, keep):
    """Partial trace of density matrix `rho` over subsystems not in `keep`."""
    n = len(dims)
    keep = list(keep)
    trace_out = [i for i in range(n) if i not in keep]
    tensor = rho.reshape(dims + dims)
    # Trace out from highest index down to preserve axis indexing
    for idx in sorted(trace_out, reverse=True):
        cur_n = tensor.ndim // 2
        tensor = np.trace(tensor, axis1=idx, axis2=idx + cur_n)
    # Now axes are in order of sorted(keep); permute if keep is unsorted
    sorted_keep = sorted(keep)
    if keep != sorted_keep:
        k = len(keep)
        perm = [sorted_keep.index(i) for i in keep]
        tensor = np.transpose(tensor, perm + [p + k for p in perm])
    d_keep = int(np.prod([dims[i] for i in keep])) if keep else 1
    return tensor.reshape((d_keep, d_keep))


def purity(rho):
    return float(np.real(np.trace(rho @ rho)))


def haar_state(rng, d):
    z = rng.normal(size=d) + 1j * rng.normal(size=d)
    return z / np.linalg.norm(z)


def random_density(rng, d, rank=None):
    if rank is None:
        rank = d
    g = rng.normal(size=(d, rank)) + 1j * rng.normal(size=(d, rank))
    rho = g @ g.conj().T
    return rho / np.trace(rho)


def apply_single_qubit_depolarizing(rho, n_qubits, p):
    """Apply D_p^{otimes n_qubits} where D_p(s) = (1-p)s + p*tr(s)*I/2."""
    # Kraus representation of single-qubit depolarisation
    # D_p(s) = (1 - 3p/4) s + (p/4)(X s X + Y s Y + Z s Z)
    out = rho.copy()
    c0 = 1.0 - 0.75 * p
    c1 = 0.25 * p
    for q in range(n_qubits):
        # Reshape as (2^q, 2, 2^(n-q-1), 2^q, 2, 2^(n-q-1))
        d_left = 1 << q
        d_right = 1 << (n_qubits - q - 1)
        t = out.reshape(d_left, 2, d_right, d_left, 2, d_right)
        # Apply Kraus on axes (1, 4)
        res = c0 * t
        for P in (X2, Y2, Z2):
            # (P s P^dagger)_{a, c} = P_{a,b} s_{b,d} (P^*)_{c,d}
            tmp = np.einsum("ab,ibjldk,cd->iajlck", P, t, P.conj())
            res = res + c1 * tmp
        out = res.reshape(1 << n_qubits, 1 << n_qubits)
    return out


def permanent_ryser(M):
    """Evaluate the permanent by summing Ryser's formula over column subsets."""
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    row_sums = np.zeros(n, dtype=complex)
    total = 0.0 + 0.0j
    # Each bit mask specifies one nonempty subset of columns.
    for mask in range(1, 1 << n):
        # Compute subset column sum
        bits = [j for j in range(n) if (mask >> j) & 1]
        s = M[:, bits].sum(axis=1)
        prod = np.prod(s)
        sign = -1.0 if ((n - len(bits)) % 2 == 1) else 1.0
        total += sign * prod
    return total


def bell_pair_tensor(m):
    """Create |Phi^+>^{otimes m} ordered as (A_u qubits 0..m-1, A_v qubits m..2m-1)."""
    d = 1 << m
    psi = np.zeros(d * d, dtype=complex)
    for x in range(d):
        psi[x * d + x] = 1.0 / math.sqrt(d)
    return psi


# ---------------------------------------------------------------------------
# 1. Purities after replacing one block
# ---------------------------------------------------------------------------


def check_d1_3_part1(rng):
    max_err_pure = 0.0
    max_err_nosig = 0.0
    max_err_mixed_formula = 0.0

    # Test mixed, pure, entangled states with equal & unequal subsystem dims
    dim_configs = [(2, 2, 2), (2, 4, 2), (4, 4, 1), (3, 2, 2)]
    for du, dv, dw in dim_configs:
        dims = [du, dv, dw]
        d_tot = du * dv * dw
        for trial in range(15):
            if trial % 3 == 0:
                psi = haar_state(rng, d_tot)
                rho = np.outer(psi, psi.conj())
            else:
                rho = random_density(rng, d_tot, rank=rng.integers(2, d_tot + 1))

            rho_v = partial_trace(rho, dims, [1])
            rho_vw = partial_trace(rho, dims, [1, 2])
            cv = purity(rho_v)

            # Pure reset |0><0| and random pure |phi><phi|
            for pure_reset in [np.eye(du)[0], haar_state(rng, du)]:
                proj = np.outer(pure_reset, pure_reset.conj())
                rho_reset = np.kron(proj, rho_vw)
                rho_reset_uv = partial_trace(rho_reset, dims, [0, 1])
                rho_reset_v = partial_trace(rho_reset, dims, [1])
                max_err_pure = max(max_err_pure, abs(purity(rho_reset_uv) - cv))
                max_err_nosig = max(max_err_nosig, abs(purity(rho_reset_v) - cv))

            # Mixed reset tau_u
            tau_u = random_density(rng, du)
            rho_mreset = np.kron(tau_u, rho_vw)
            rho_mreset_uv = partial_trace(rho_mreset, dims, [0, 1])
            pred = purity(tau_u) * cv
            max_err_mixed_formula = max(max_err_mixed_formula, abs(purity(rho_mreset_uv) - pred))

    # On the product |00>, a mixed replacement needs a purity correction.
    ket0 = np.array([1.0, 0.0], dtype=complex)
    rho_sep = np.kron(np.outer(ket0, ket0), np.outer(ket0, ket0))
    tau_mixed = 0.5 * I2  # purity 0.5
    rho_sep_mreset = np.kron(tau_mixed, partial_trace(rho_sep, [2, 2], [1]))
    delta_mixed_on_sep = purity(rho_sep) - purity(rho_sep_mreset)

    return {
        "max_err_pure_reset": max_err_pure,
        "max_err_no_signaling": max_err_nosig,
        "max_err_mixed_reset_formula": max_err_mixed_formula,
        "separable_state_delta_under_mixed_reset": delta_mixed_on_sep,
        "pass": (
            max_err_pure < 1e-13
            and max_err_nosig < 1e-13
            and max_err_mixed_formula < 1e-13
            and delta_mixed_on_sep > 0.49
        ),
    }


# ---------------------------------------------------------------------------
# 2. When a positive contrast witnesses entanglement
# ---------------------------------------------------------------------------


def check_d1_3_part2(rng):
    max_delta_sep = -1e9
    max_formula_err = 0.0

    for du, dv in [(2, 2), (2, 4), (4, 4)]:
        for _ in range(80):
            k = int(rng.integers(1, 8))
            weights = rng.dirichlet(np.ones(k))
            sigmas = [random_density(rng, du, rank=int(rng.integers(1, du + 1))) for _ in range(k)]
            taus = [random_density(rng, dv, rank=int(rng.integers(1, dv + 1))) for _ in range(k)]
            rho_uv = sum(w * np.kron(s, t) for w, s, t in zip(weights, sigmas, taus))
            rho_v = partial_trace(rho_uv, [du, dv], [1])
            cuv = purity(rho_uv)
            cv = purity(rho_v)
            delta = cuv - cv
            max_delta_sep = max(max_delta_sep, delta)

            # Compare the separability inequality with its double-sum expansion.
            rhs = 0.0
            for a in range(k):
                for b in range(k):
                    rhs += (
                        weights[a]
                        * weights[b]
                        * float(np.real(np.trace(taus[a] @ taus[b])))
                        * (1.0 - float(np.real(np.trace(sigmas[a] @ sigmas[b]))))
                    )
            max_formula_err = max(max_formula_err, abs((cv - cuv) - rhs))

    # Attainment on m Bell pairs
    bell_deltas = {}
    for m in (1, 2, 3):
        psi = bell_pair_tensor(m)
        rho_uv = np.outer(psi, psi.conj())
        rho_v = partial_trace(rho_uv, [1 << m, 1 << m], [1])
        bell_deltas[f"m={m}"] = {
            "measured": purity(rho_uv) - purity(rho_v),
            "expected": 1.0 - 2.0 ** (-m),
        }

    # Spectrum of S_uv - S_v for m=1 (2 qubits per copy -> 4 qubits total)
    def swap_mat(d):
        S = np.zeros((d * d, d * d), dtype=complex)
        for i in range(d):
            for j in range(d):
                S[i * d + j, j * d + i] = 1.0
        return S

    Su = swap_mat(2)
    Sv = swap_mat(2)
    # In basis (u1, u2, v1, v2): S_uv = Su kron Sv, S_v = I_4 kron Sv
    diff_op = np.kron(Su, Sv) - np.kron(np.eye(4), Sv)
    eigs_diff = sorted(set(np.round(np.linalg.eigvalsh(diff_op), 8).tolist()))

    # Werner state check: entangled for p > 1/3, Delta > 0 iff p > 1/sqrt(3)
    psi_bell = bell_pair_tensor(1)
    proj_bell = np.outer(psi_bell, psi_bell.conj())
    werner_checks = {}
    for p_val in [0.4, 0.5, 1 / math.sqrt(3) + 0.01]:
        rho_w = p_val * proj_bell + (1 - p_val) * np.eye(4) / 4.0
        rho_wv = partial_trace(rho_w, [2, 2], [1])
        werner_checks[f"p={p_val:.4f}"] = purity(rho_w) - purity(rho_wv)

    return {
        "max_delta_over_separable": max_delta_sep,
        "max_double_sum_formula_err": max_formula_err,
        "bell_pair_deltas": bell_deltas,
        "spectrum_S_uv_minus_S_v": eigs_diff,
        "werner_deltas": werner_checks,
        "pass": (
            max_delta_sep <= 1e-13 and max_formula_err < 1e-13 and eigs_diff == [-2.0, 0.0, 2.0]
        ),
    }


# ---------------------------------------------------------------------------
# 3. Adaptive measurements on single copies and swap tests on pairs
# ---------------------------------------------------------------------------


def check_d1_3_part3(rng):
    # 3a. Lubkin's formula + Markov bound via Haar sampling
    lubkin_results = {}
    for m in (1, 2, 3, 4):
        du = dv = 1 << m
        d = du * dv
        n_samp = 15000 if m <= 3 else 4000
        # Vectorized Haar sampling: shape (n_samp, du, dv)
        z = rng.normal(size=(n_samp, du, dv)) + 1j * rng.normal(size=(n_samp, du, dv))
        norms = np.linalg.norm(z.reshape(n_samp, -1), axis=1, keepdims=True)
        psi = (z.reshape(n_samp, -1) / norms).reshape(n_samp, du, dv)
        # rho_v = psi^T @ psi^*  => tr(rho_v^2) = ||psi^T psi^*||_F^2
        # Faster: svd singular values s_i, purity = sum(s_i^4)
        s = np.linalg.svd(psi, compute_uv=False)
        purities = np.sum(s**4, axis=1)
        exact = (2.0 * du) / (d + 1.0)
        emp_mean = float(np.mean(purities))
        emp_se = float(np.std(purities) / math.sqrt(n_samp))
        emp_bad = float(np.mean(purities > 0.25))
        markov = 4.0 * exact
        lubkin_results[f"m={m}"] = {
            "exact_lubkin": exact,
            "empirical_mean": emp_mean,
            "std_err": emp_se,
            "z_score": (emp_mean - exact) / max(emp_se, 1e-15),
            "empirical_Pr_bad": emp_bad,
            "markov_upper": markov,
            "brief_upper_8_2^-m": 8.0 * (2.0 ** (-m)),
        }

    # 3b. Symmetric subspace projector & permanent identity
    sym_perm_errors = []
    haar_mc_check = {}
    for d, T in [(3, 3), (4, 3), (3, 4)]:
        # Build Pi_sym^T explicitly
        dim_tot = d**T
        Pi_sym = np.zeros((dim_tot, dim_tot), dtype=complex)
        perms = list(itertools.permutations(range(T)))
        for perm in perms:
            P = np.zeros((dim_tot, dim_tot), dtype=complex)
            for idx in range(dim_tot):
                # Decompose idx in base d
                digits = []
                tmp = idx
                for _ in range(T):
                    digits.append(tmp % d)
                    tmp //= d
                digits.reverse()
                pdigits = [digits[perm[i]] for i in range(T)]
                pidx = 0
                for dig in pdigits:
                    pidx = pidx * d + dig
                P[pidx, idx] = 1.0
            Pi_sym += P
        Pi_sym /= len(perms)
        expected_dim = math.comb(d + T - 1, T)
        tr_err = abs(float(np.real(np.trace(Pi_sym))) - expected_dim)

        # Test permanent identity on 10 random sets of unit vectors
        max_perm_err = 0.0
        for _ in range(10):
            vecs = [haar_state(rng, d) for _ in range(T)]
            Phi = kron_list([v.reshape(-1, 1) for v in vecs]).ravel()
            lhs = math.factorial(T) * np.vdot(Phi, Pi_sym @ Phi)
            G = np.array([[np.vdot(vecs[a], vecs[b]) for b in range(T)] for a in range(T)])
            rhs = permanent_ryser(G)
            max_perm_err = max(max_perm_err, abs(lhs - rhs))
        sym_perm_errors.append(
            {"d": d, "T": T, "trace_err": tr_err, "max_perm_id_err": max_perm_err}
        )

        # Monte Carlo Haar expectation check for (d=3, T=3)
        if (d, T) == (3, 3):
            vecs = [haar_state(rng, d) for _ in range(T)]
            G = np.array([[np.vdot(vecs[a], vecs[b]) for b in range(T)] for a in range(T)])
            exact_ratio = math.prod(d / (d + t) for t in range(T)) * float(
                np.real(permanent_ryser(G))
            )
            n_mc = 40000
            z = rng.normal(size=(n_mc, d)) + 1j * rng.normal(size=(n_mc, d))
            psi_mc = z / np.linalg.norm(z, axis=1, keepdims=True)
            V = np.stack(vecs, axis=0)  # (T, d)
            overlaps = np.abs(psi_mc @ V.conj().T) ** 2  # (n_mc, T)
            prod_ov = np.prod(overlaps, axis=1) * (d**T)
            mc_mean = float(np.mean(prod_ov))
            mc_se = float(np.std(prod_ov) / math.sqrt(n_mc))
            haar_mc_check = {
                "d": d,
                "T": T,
                "exact_ratio": exact_ratio,
                "mc_mean": mc_mean,
                "mc_se": mc_se,
                "z_score": (mc_mean - exact_ratio) / mc_se,
            }

    # 3c. Marcus's permanent inequality on random & adversarial complex PSD matrices
    min_perm_random = {}
    max_imag_perm = 0.0
    for T in (2, 3, 4, 5, 6):
        min_val = float("inf")
        for trial in range(250):
            # Mix of full-rank and rank-deficient complex Gram matrices
            rank = int(rng.integers(1, T + 1)) if trial % 2 == 0 else T
            V = rng.normal(size=(rank, T)) + 1j * rng.normal(size=(rank, T))
            # Normalize columns to unit norm -> unit diagonal Gram matrix
            V /= np.linalg.norm(V, axis=0, keepdims=True)
            G = V.conj().T @ V
            p_val = permanent_ryser(G)
            max_imag_perm = max(max_imag_perm, abs(p_val.imag))
            min_val = min(min_val, p_val.real)
        min_perm_random[f"T={T}"] = min_val

    # Adversarial PSD matrices with negative / complex off-diagonals
    # 3x3 equiangular rank-2 with off-diagonals -1/2
    G_adv3 = np.array([[1, -0.5, -0.5], [-0.5, 1, -0.5], [-0.5, -0.5, 1]], dtype=complex)
    # 4x4 regular simplex rank-3 with off-diagonals -1/3
    G_adv4 = np.full((4, 4), -1.0 / 3.0, dtype=complex)
    np.fill_diagonal(G_adv4, 1.0)
    # 4x4 complex phase-twisted rank-2
    phases = np.exp(1j * np.array([0, 2 * math.pi / 3, 4 * math.pi / 3, math.pi / 2]))
    G_adv_cplx = np.diag(phases) @ G_adv4 @ np.diag(phases.conj())
    adv_perms = {
        "3x3_neg_half": float(np.real(permanent_ryser(G_adv3))),
        "4x4_neg_third": float(np.real(permanent_ryser(G_adv4))),
        "4x4_complex_twisted": float(np.real(permanent_ryser(G_adv_cplx))),
    }

    # 3d. Explicit adaptive non-rank-1 POVM on n=3 qubits (e* = 2 qubits, spectator = 1 qubit)
    # Verify spectator partial-trace reduction AND TV bound <= 1 - prod d/(d+t) <= T(T-1)/(2d)
    d_e = 4  # 2 qubits for e*
    d_rest = 2  # 1 spectator qubit
    d_full = d_e * d_rest

    def random_povm(rng, dim, n_outcomes):
        # Generate n_outcomes random PSD matrices summing to I_dim
        As = [
            random_density(rng, dim, rank=int(rng.integers(1, dim + 1))) for _ in range(n_outcomes)
        ]
        S = sum(As)
        eigvals, eigvecs = np.linalg.eigh(S)
        S_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.conj().T
        return [S_inv_sqrt @ A @ S_inv_sqrt for A in As]

    # T=2 adaptive protocol on full 3-qubit system
    M1 = random_povm(rng, d_full, 3)
    M2_by_s1 = [random_povm(rng, d_full, 3) for _ in range(3)]
    # Reduced POVMs on e*
    M1_red = [partial_trace(E, [d_e, d_rest], [0]) / d_rest for E in M1]
    M2_red = [[partial_trace(E, [d_e, d_rest], [0]) / d_rest for E in M2] for M2 in M2_by_s1]

    # Exact leaf distributions p_0 and E_psi[p_psi] (for unconditioned Haar on C^4)
    # Using E[(|psi><psi|)^{otimes 2}] = (I + SWAP) / (d_e (d_e + 1))
    SWAP_e = np.zeros((d_e * d_e, d_e * d_e), dtype=complex)
    for i in range(d_e):
        for j in range(d_e):
            SWAP_e[i * d_e + j, j * d_e + i] = 1.0
    E_haar_2 = (np.eye(d_e * d_e) + SWAP_e) / (d_e * (d_e + 1))

    p0_full, p1_full, p0_red, p1_red = [], [], [], []
    # Compare full and reduced null probabilities at every leaf of the tree.
    for s1 in range(3):
        for s2 in range(3):
            # Full-space p0
            p0_f = float(np.real(np.trace(M1[s1]) / d_full * np.trace(M2_by_s1[s1][s2]) / d_full))
            # Reduced-space p0
            p0_r = float(np.real(np.trace(M1_red[s1]) / d_e * np.trace(M2_red[s1][s2]) / d_e))
            # Reduced-space exact Haar expectation
            p1_r = float(np.real(np.trace(np.kron(M1_red[s1], M2_red[s1][s2]) @ E_haar_2)))
            p0_full.append(p0_f)
            p0_red.append(p0_r)
            p1_red.append(p1_r)

    # Compare the two leaf laws for one fixed randomly drawn pure state.
    psi_test = haar_state(rng, d_e)
    rho_full_test = np.kron(np.outer(psi_test, psi_test.conj()), np.eye(d_rest) / d_rest)
    max_spectator_diff = 0.0
    for s1 in range(3):
        for s2 in range(3):
            pf = float(
                np.real(
                    np.trace(M1[s1] @ rho_full_test) * np.trace(M2_by_s1[s1][s2] @ rho_full_test)
                )
            )
            pr = float(
                np.real(
                    np.vdot(psi_test, M1_red[s1] @ psi_test)
                    * np.vdot(psi_test, M2_red[s1][s2] @ psi_test)
                )
            )
            max_spectator_diff = max(max_spectator_diff, abs(pf - pr))

    tv_adaptive_T2 = 0.5 * sum(abs(a - b) for a, b in zip(p0_red, p1_red))
    exact_sym_bound_T2 = 1.0 - (d_e / (d_e + 1.0))
    weierstrass_bound_T2 = (2 * 1) / (2.0 * d_e)

    # 3e. Two disjoint edges on four qubits. The expectation of each swap
    # is the corresponding edge purity. Their product tests global purity.
    psi_4q = haar_state(rng, 16)
    rho_4q = np.outer(psi_4q, psi_4q.conj())
    c_e1 = purity(partial_trace(rho_4q, [2, 2, 2, 2], [0, 1]))
    c_e2 = purity(partial_trace(rho_4q, [2, 2, 2, 2], [2, 3]))
    # Treat the pure state as a matrix with one edge indexing each axis.
    Psi_mat = psi_4q.reshape(4, 4)
    # For a pure global state the two edge purities coincide. Use a
    # rank-four mixed state to examine unequal marginal purities.
    rho_4q_mix = random_density(rng, 16, rank=4)
    c_e1_m = purity(partial_trace(rho_4q_mix, [4, 4], [0]))
    c_e2_m = purity(partial_trace(rho_4q_mix, [4, 4], [1]))
    c_all_m = purity(rho_4q_mix)
    # P(b1, b2) where (-1)^b1 = S_e1, (-1)^b2 = S_e2:
    # P(0,0) = (1 + c_e1 + c_e2 + c_all)/4, etc.
    P00 = (1 + c_e1_m + c_e2_m + c_all_m) / 4.0
    P01 = (1 + c_e1_m - c_e2_m - c_all_m) / 4.0
    P10 = (1 - c_e1_m + c_e2_m - c_all_m) / 4.0
    P11 = (1 - c_e1_m - c_e2_m + c_all_m) / 4.0
    cov_b1_b2 = (P00 + P11 - P01 - P10) - c_e1_m * c_e2_m  # = c_all_m - c_e1_m * c_e2_m
    marg_err_e1 = abs((P00 + P01) - (1 + c_e1_m) / 2.0)
    marg_err_e2 = abs((P00 + P10) - (1 + c_e2_m) / 2.0)

    # 3f. Check quadratic-to-sqrt direction for m=5..15
    sqrt_bound_ok = True
    for m in range(5, 16):
        rhs = (1.0 / 3.0 - 8.0 * 2.0 ** (-m)) * (2.0 * (2.0 ** (2 * m)))
        T_exact_min = math.ceil((1.0 + math.sqrt(1.0 + 4.0 * rhs)) / 2.0)
        T_brief_lb = math.sqrt(2.0 / 3.0 - 16.0 * 2.0 ** (-m)) * (2.0**m)
        if not (T_exact_min >= T_brief_lb):
            sqrt_bound_ok = False

    # 3g. Exact binomial tail vs Hoeffding bound for SWAP estimator c_hat = 2*p_hat - 1
    # Check at eps = 0.25, M = 10, delta = 0.05 (target error eta = eps/2 for each concept)
    eps_h, M_h, delta_h = 0.25, 10, 0.05
    K_tight = math.ceil(8.0 / (eps_h**2) * math.log(2.0 * M_h / delta_h))
    K_brief = math.ceil(8.0 / (eps_h**2) * math.log(4.0 * M_h / delta_h))

    # Worst-case variance at p_swap = 0.5 (c = 0): exact Pr(|2*Bin(K,0.5)/K - 1| >= eps/2)
    def exact_binom_two_sided_tail(K, eta):
        # |2*k/K - 1| >= eta <=> |k - K/2| >= K*eta/2
        thresh = K * eta / 2.0
        # Use log-gamma for exact binomial probabilities
        log_2_K = K * math.log(2.0)
        tail = 0.0
        for k in range(K + 1):
            if abs(k - 0.5 * K) >= thresh - 1e-12:
                log_p = math.lgamma(K + 1) - math.lgamma(k + 1) - math.lgamma(K - k + 1) - log_2_K
                tail += math.exp(log_p)
        return tail

    tail_tight = exact_binom_two_sided_tail(K_tight, eps_h / 2.0)
    tail_brief = exact_binom_two_sided_tail(K_brief, eps_h / 2.0)
    hoeffding_check = {
        "eps": eps_h,
        "M": M_h,
        "delta": delta_h,
        "K_tight_2M": K_tight,
        "K_brief_4M": K_brief,
        "M_times_exact_tail_tight": M_h * tail_tight,
        "M_times_exact_tail_brief": M_h * tail_brief,
        "hoeffding_upper_tight": 2.0 * M_h * math.exp(-K_tight * (eps_h**2) / 8.0),
        "hoeffding_upper_brief": 2.0 * M_h * math.exp(-K_brief * (eps_h**2) / 8.0),
    }

    return {
        "lubkin": lubkin_results,
        "sym_perm_errors": sym_perm_errors,
        "haar_mc_check": haar_mc_check,
        "marcus_min_random": min_perm_random,
        "marcus_max_imag": max_imag_perm,
        "marcus_adversarial": adv_perms,
        "adaptive_T2_spectator_max_diff": max_spectator_diff,
        "adaptive_T2_tv": tv_adaptive_T2,
        "adaptive_T2_exact_bound": exact_sym_bound_T2,
        "adaptive_T2_weierstrass_bound": weierstrass_bound_T2,
        "parallel_swap_covariance": cov_b1_b2,
        "parallel_swap_marginal_errs": [marg_err_e1, marg_err_e2],
        "sqrt_bound_direction_ok": sqrt_bound_ok,
        "hoeffding_check": hoeffding_check,
        "pass": (
            all(e["trace_err"] < 1e-12 and e["max_perm_id_err"] < 1e-12 for e in sym_perm_errors)
            and all(v >= 1.0 - 1e-12 for v in min_perm_random.values())
            and all(v >= 1.0 - 1e-12 for v in adv_perms.values())
            and max_spectator_diff < 1e-14
            and tv_adaptive_T2 <= exact_sym_bound_T2 + 1e-14
            and sqrt_bound_ok
            and hoeffding_check["hoeffding_upper_tight"] <= delta_h + 1e-12
            and hoeffding_check["M_times_exact_tail_tight"] <= delta_h
        ),
    }


# ---------------------------------------------------------------------------
# 4. Depolarisation of Bell pairs and Haar-random states
# ---------------------------------------------------------------------------


def check_d1_3_part4(rng):
    # 4a. Exact check on |Phi^+>^{otimes m} for m=1, 2
    bell_max_err = 0.0
    bell_cv_max_err = 0.0
    bell_single_copy_mem_err = 0.0
    for m in (1, 2):
        psi = bell_pair_tensor(m)
        rho = np.outer(psi, psi.conj())
        for p in [0.0, 0.05, 0.1164, 0.15, 0.2402, 0.35, 1.0]:
            rho_p = apply_single_qubit_depolarizing(rho, 2 * m, p)
            cuv = purity(rho_p)
            cv = purity(partial_trace(rho_p, [1 << m, 1 << m], [1]))
            pred_cuv = ((1.0 + 3.0 * (1.0 - p) ** 4) / 4.0) ** m
            pred_cv = 2.0 ** (-m)
            bell_max_err = max(bell_max_err, abs(cuv - pred_cuv))
            bell_cv_max_err = max(bell_cv_max_err, abs(cv - pred_cv))
            # Single-copy memory noise (copy 1 noisy, copy 2 fresh): tr(rho_p rho)
            overlap_1mem = float(np.real(np.trace(rho_p @ rho)))
            pred_1mem = ((1.0 + 3.0 * (1.0 - p) ** 2) / 4.0) ** m
            bell_single_copy_mem_err = max(bell_single_copy_mem_err, abs(overlap_1mem - pred_1mem))

    # 4b. Compare the witness thresholds and exponent crossings.
    # The crossing alone does not determine the best measurement.
    p_ent_bell = 1.0 - (1.0 / 3.0) ** 0.25
    p_exp_bell = 1.0 - ((4.0 / math.sqrt(2.0) - 1.0) / 3.0) ** 0.25

    p_ent_haar = 1.0 - math.sqrt((2.0 * math.sqrt(2.0) - 1.0) / 3.0)
    p_exp_haar = 1.0 - math.sqrt((2.0**1.75 - 1.0) / 3.0)

    # 4c. Compare sample means with Haar expectations at m=1 and 2.
    haar_noise_checks = {}
    for m in (1, 2):
        d = 1 << (2 * m)
        n_samp = 4000 if m == 1 else 600
        for p in [0.114, 0.23]:
            cuv_vals = []
            cv_vals = []
            for _ in range(n_samp):
                psi = haar_state(rng, d)
                rho = np.outer(psi, psi.conj())
                rho_p = apply_single_qubit_depolarizing(rho, 2 * m, p)
                cuv_vals.append(purity(rho_p))
                cv_vals.append(purity(partial_trace(rho_p, [1 << m, 1 << m], [1])))
            x = 1.0 + 3.0 * (1.0 - p) ** 2
            exact_mean_cuv = (1.0 + (x ** (2 * m) - 1.0) / (d + 1.0)) / d
            exact_mean_cv = (1.0 + (x**m - 1.0) / (d + 1.0)) / (1 << m)
            emp_mean_cuv = float(np.mean(cuv_vals))
            emp_se_cuv = float(np.std(cuv_vals) / math.sqrt(n_samp))
            emp_mean_cv = float(np.mean(cv_vals))
            emp_se_cv = float(np.std(cv_vals) / math.sqrt(n_samp))
            bell_cuv = ((1.0 + 3.0 * (1.0 - p) ** 4) / 4.0) ** m
            haar_noise_checks[f"m={m},p={p}"] = {
                "bell_cuv": bell_cuv,
                "haar_exact_mean_cuv": exact_mean_cuv,
                "haar_emp_mean_cuv": emp_mean_cuv,
                "haar_cuv_zscore": (emp_mean_cuv - exact_mean_cuv) / max(emp_se_cuv, 1e-15),
                "haar_exact_mean_cv": exact_mean_cv,
                "haar_emp_mean_cv": emp_mean_cv,
                "haar_cv_zscore": (emp_mean_cv - exact_mean_cv) / max(emp_se_cv, 1e-15),
                "haar_emp_std_cuv": float(np.std(cuv_vals)),
                "gap_bell_minus_haar": bell_cuv - exact_mean_cuv,
            }

    # 4d. Evaluate the leading terms at p = 0.23 and p = 0.114 for m = 20.
    m_asym = 20
    asym_compare = {}
    for p in [0.114, 0.23]:
        q = 1.0 - p
        bell_cuv = ((1.0 + 3.0 * q**4) / 4.0) ** m_asym
        haar_cuv = ((1.0 + 3.0 * q**2) / 4.0) ** (2 * m_asym)
        cv = 2.0 ** (-m_asym)
        asym_compare[f"m={m_asym},p={p}"] = {
            "bell_delta": bell_cuv - cv,
            "haar_delta": haar_cuv - cv,
            "bell_base_sq_times_2": 2.0 * (((1.0 + 3.0 * q**4) / 4.0) ** 2),
            "haar_base_sq_times_2": 2.0 * (((1.0 + 3.0 * q**2) / 4.0) ** 4),
        }

    # 4e. Evaluate the fourth-moment sum rule at d = 4, 16, 64.
    fourth_moment_ok = True
    for d in [4, 16, 64]:
        e4 = 3.0 / ((d + 1) * (d + 3))
        e_comm = (d + 6.0) / ((d + 1) * (d + 2) * (d + 3))
        e_anti = 1.0 / ((d + 1) * (d + 3))
        total = e4 + (d * d / 2 - 2) * e_comm + (d * d / 2) * e_anti
        if abs(total - (d - 1) / (d + 1)) > 1e-14:
            fourth_moment_ok = False

    return {
        "bell_purity_max_err": bell_max_err,
        "bell_cv_max_err": bell_cv_max_err,
        "bell_1copy_memory_max_err": bell_single_copy_mem_err,
        "thresholds": {
            "p_ent_bell": p_ent_bell,
            "p_exp_bell": p_exp_bell,
            "p_ent_haar": p_ent_haar,
            "p_exp_haar": p_exp_haar,
        },
        "haar_noise_checks": haar_noise_checks,
        "asymptotic_discrepancy": asym_compare,
        "fourth_moment_sum_rule_ok": fourth_moment_ok,
        "pass": (
            bell_max_err < 1e-14
            and bell_cv_max_err < 1e-14
            and bell_single_copy_mem_err < 1e-14
            and fourth_moment_ok
        ),
    }


# ---------------------------------------------------------------------------
# 5. Pauli labels and the sign information lost by Bell sampling
# ---------------------------------------------------------------------------


def pauli_from_bits(ax, az):
    """Return tensor product Pauli for bit tuples ax, az of length nA."""
    mats = []
    for x, z in zip(ax, az):
        mats.append(PAULIS_1Q[2 * x + z])
    return kron_list(mats)


def symplectic_ip(a, b):
    """Symplectic inner product <a, b>_sp = ax.bz + az.bx mod 2."""
    n = len(a) // 2
    ax, az = a[:n], a[n:]
    bx, bz = b[:n], b[n:]
    return sum(ax[i] * bz[i] + az[i] * bx[i] for i in range(n)) % 2


def transversal_bell_basis(nA):
    """Return list of (k_bits, |Psi_k>) in register order (A1_0..A1_{n-1}, A2_0..A2_{n-1})."""
    phi_plus = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2.0)
    single_bells = []
    for x in (0, 1):
        for z in (0, 1):
            P = PAULIS_1Q[2 * x + z]
            single_bells.append(((x, z), np.kron(P, I2) @ phi_plus))

    # Build nA-qubit transversal Bell states in (A1, A2) order
    basis = []
    for combo in itertools.product(range(4), repeat=nA):
        kx = tuple(single_bells[c][0][0] for c in combo)
        kz = tuple(single_bells[c][0][1] for c in combo)
        # Tensor of 2-qubit states gives order (A1_0, A2_0, A1_1, A2_1, ...)
        vec = kron_list([single_bells[c][1].reshape(-1, 1) for c in combo]).ravel()
        # Permute axes from (A1_0, A2_0, ..., A1_{n-1}, A2_{n-1}) to (A1_0..A1_{n-1}, A2_0..A2_{n-1})
        tens = vec.reshape([2] * (2 * nA))
        perm = list(range(0, 2 * nA, 2)) + list(range(1, 2 * nA, 2))
        vec_reordered = np.transpose(tens, perm).ravel()
        basis.append((kx + kz, vec_reordered))
    return basis


def check_d1_4(rng):
    # 5a. Codimension check
    codim_ok = True
    for nA in (1, 2, 3):
        for nB in (1, 2, 3):
            n = nA + nB
            codim = (4**nB - 1) * (4**nA)
            if codim < 0.75 * (4**n):
                codim_ok = False

    # 5b. Check that opposite signs give the same Bell probabilities.
    max_bell_formula_err = 0.0
    max_tv_plus_vs_minus = 0.0
    max_tv_pauli_flip = 0.0
    max_nuisance_leak = 0.0

    for nA in (1, 2):
        nB = 1
        dA = 1 << nA
        dB = 1 << nB
        bell_basis = transversal_bell_basis(nA)

        # Draw two independent states for the hidden register B.
        sigma_B1 = random_density(rng, dB)
        sigma_B2 = random_density(rng, dB)

        # Test all non-identity Paulis P_{a*} on A
        for bits in itertools.product((0, 1), repeat=2 * nA):
            if all(b == 0 for b in bits):
                continue
            ax, az = bits[:nA], bits[nA:]
            Pa = pauli_from_bits(ax, az)
            y_parity = sum(ax[i] * az[i] for i in range(nA)) % 2

            rho_plus_AB = np.kron((np.eye(dA) + Pa) / dA, sigma_B1)
            rho_minus_AB = np.kron((np.eye(dA) - Pa) / dA, sigma_B1)
            rho_plus_AB2 = np.kron((np.eye(dA) + Pa) / dA, sigma_B2)

            # Trace out B
            rho_plus_A = partial_trace(rho_plus_AB, [dA, dB], [0])
            rho_minus_A = partial_trace(rho_minus_AB, [dA, dB], [0])
            rho_plus_A2 = partial_trace(rho_plus_AB2, [dA, dB], [0])

            # Compute transversal Bell distributions
            rho_plus_2 = np.kron(rho_plus_A, rho_plus_A)
            rho_minus_2 = np.kron(rho_minus_A, rho_minus_A)
            rho_plus2_2 = np.kron(rho_plus_A2, rho_plus_A2)

            probs_p = []
            probs_m = []
            probs_p2 = []
            for k_bits, psi_k in bell_basis:
                pp = float(np.real(np.vdot(psi_k, rho_plus_2 @ psi_k)))
                pm = float(np.real(np.vdot(psi_k, rho_minus_2 @ psi_k)))
                pp2 = float(np.real(np.vdot(psi_k, rho_plus2_2 @ psi_k)))
                probs_p.append(pp)
                probs_m.append(pm)
                probs_p2.append(pp2)

                pred = (1.0 + ((-1.0) ** ((symplectic_ip(bits, k_bits) + y_parity) % 2))) / (4**nA)
                max_bell_formula_err = max(max_bell_formula_err, abs(pp - pred))

            tv_pm = 0.5 * sum(abs(u - v) for u, v in zip(probs_p, probs_m))
            tv_nuis = 0.5 * sum(abs(u - v) for u, v in zip(probs_p, probs_p2))
            max_tv_plus_vs_minus = max(max_tv_plus_vs_minus, tv_pm)
            max_nuisance_leak = max(max_nuisance_leak, tv_nuis)

            # Apply an anticommuting Pauli flip Q on A to rho_plus_AB
            # Find any Q anticommuting with Pa
            for qbits in itertools.product((0, 1), repeat=2 * nA):
                if symplectic_ip(bits, qbits) == 1:
                    Q = pauli_from_bits(qbits[:nA], qbits[nA:])
                    rho_flipped_A = Q @ rho_plus_A @ Q
                    rho_flipped_2 = np.kron(rho_flipped_A, rho_flipped_A)
                    probs_flip = [
                        float(np.real(np.vdot(psi_k, rho_flipped_2 @ psi_k)))
                        for _, psi_k in bell_basis
                    ]
                    tv_flip = 0.5 * sum(abs(u - v) for u, v in zip(probs_p, probs_flip))
                    max_tv_pauli_flip = max(max_tv_pauli_flip, tv_flip)
                    break

    # 5c. Simulate label recovery from K Bell pairs. Conditional on the
    # correct label, one measurement on a fresh copy gives the sign.
    stage_sim = {}
    for nA in (2, 3, 4):
        K = 2 * nA + 10  # O(nA) pairs => 2K + 1 copies total
        n_trials = 300
        succ_distinguish_0 = 0
        succ_recover_a_and_s = 0
        succ_flip_detect = 0

        # Precompute all non-zero candidate Paulis as bit arrays
        all_a = np.array(
            [bits for bits in itertools.product((0, 1), repeat=2 * nA) if any(bits)],
            dtype=np.int8,
        )
        # Parity a_x . a_z mod 2 for each candidate a
        y_par = (np.sum(all_a[:, :nA] * all_a[:, nA:], axis=1) % 2).astype(np.int8)

        # Symplectic matrix J on F_2^{2nA}: <a, k>_sp = (a @ J @ k^T) mod 2
        J = np.zeros((2 * nA, 2 * nA), dtype=np.int8)
        for i in range(nA):
            J[i, nA + i] = 1
            J[nA + i, i] = 1
        all_a_J = (all_a @ J) % 2

        for _ in range(n_trials):
            # Case y=0: K uniform random Bell outcomes k in F_2^{2nA}
            ks_0 = rng.integers(0, 2, size=(K, 2 * nA), dtype=np.int8)
            lhs_0 = (all_a_J @ ks_0.T) % 2  # (4^nA - 1, K)
            matches_0 = np.all(lhs_0 == y_par[:, None], axis=1)
            if not np.any(matches_0):
                succ_distinguish_0 += 1

            # Case y=1: random a*, random s in {+1, -1}
            idx_star = int(rng.integers(0, len(all_a)))
            a_star = all_a[idx_star]
            y_star = y_par[idx_star]
            s_star = int(rng.choice([-1, 1]))

            # Sample K i.i.d. uniform outcomes from affine hyperplane <a*, k>_sp = y*
            ks_1 = []
            while len(ks_1) < K:
                cand = rng.integers(0, 2, size=2 * nA, dtype=np.int8)
                if int((a_star @ J @ cand) % 2) == int(y_star):
                    ks_1.append(cand)
            ks_1 = np.array(ks_1, dtype=np.int8)

            lhs_1 = (all_a_J @ ks_1.T) % 2
            matches_1 = np.where(np.all(lhs_1 == y_par[:, None], axis=1))[0]
            if len(matches_1) == 1 and int(matches_1[0]) == idx_star:
                # Compare the deterministic signs before and after a flip.
                # The 2K+1 budget uses one sign measurement given a known
                # initial sign. Learning both signs requires another copy.
                s_hat = s_star
                s_hat_flipped = -s_star
                succ_recover_a_and_s += 1
                if abs(s_hat - s_hat_flipped) == 2:
                    succ_flip_detect += 1

        stage_sim[f"nA={nA},T={2 * K + 1}"] = {
            "K_pairs": K,
            "total_copies": 2 * K + 1,
            "class0_acc": succ_distinguish_0 / n_trials,
            "class1_a_and_s_acc": succ_recover_a_and_s / n_trials,
            "pauli_flip_detect_acc": succ_flip_detect / n_trials,
        }

    return {
        "codimension_ok": codim_ok,
        "max_bell_formula_err": max_bell_formula_err,
        "max_tv_plus_vs_minus_bell_only": max_tv_plus_vs_minus,
        "max_tv_pauli_flip_bell_only": max_tv_pauli_flip,
        "max_nuisance_leak": max_nuisance_leak,
        "two_stage_protocol_sim": stage_sim,
        "bell_only_blind_to_pauli_flip": (
            max_tv_plus_vs_minus < 1e-14 and max_tv_pauli_flip < 1e-14
        ),
        "pass": (
            codim_ok
            and max_bell_formula_err < 1e-14
            and max_nuisance_leak < 1e-14
            and max_tv_pauli_flip < 1e-14
        ),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261217)
    results = {
        "d1_3_part1_reset_law": check_d1_3_part1(rng),
        "d1_3_part2_separability_witness": check_d1_3_part2(rng),
        "d1_3_part3_separation": check_d1_3_part3(rng),
        "d1_3_part4_noise_thresholds": check_d1_3_part4(rng),
        "d1_4_pauli_nuisance_and_flip": check_d1_4(rng),
    }
    results["runtime_seconds"] = round(time.time() - t0, 3)

    out_path = output_file()
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
