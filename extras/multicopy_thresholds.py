"""Fit Boolean targets with kernels on k copies of the input.

The target specifies only repeated basis strings. A physical kernel
also has to lie in [-1,1] on every tuple of strings. Compare the fits
with and without this bound. Fields labelled exact use a numerical
tolerance of 1e-8 for the linear programme.
"""

from _output import output_file
import json
from itertools import combinations, product
import numpy as np
from scipy.optimize import linprog


def multiaffine_basis_eval(n, k):
    """Evaluate a symmetric basis on k copies of the sign cube.

    Each factor is either 1 (index 0) or one of the local signs x_i.
    A multiset records which factors occur, ignoring copy order.
    where 0 denotes the constant 1 and i in 1..n denotes x_i.
    For a multiset (i_1 <= ... <= i_k), the symmetrized monomial evaluated on
    (x^(1), ..., x^(k)) is the average over all k! permutations of copies of
    prod_{r=1}^k x^(r)_{i_r} (with x^(r)_0 = 1).
    """
    verts_1 = np.array(list(product([-1, 1], repeat=n)), dtype=float)
    # Prepend constant column 1 -> shape (2^n, n+1)
    feat_1 = np.column_stack([np.ones(len(verts_1)), verts_1])
    # All k-tuples of vertices -> index grid
    num_v = len(verts_1)
    idx_tuples = list(product(range(num_v), repeat=k))
    # Symmetrized basis indexed by non-decreasing k-tuples from 0..n
    from itertools import combinations_with_replacement, permutations

    multisets = list(combinations_with_replacement(range(n + 1), k))

    # Build design matrix on all (2^n)^k vertices of ({-1,1}^n)^k
    # (For diagonal evaluation x^(1)=...=x^(k)=x, just take diagonal rows)
    M_full = np.zeros((len(idx_tuples), len(multisets)), dtype=float)
    perms = list(permutations(range(k)))
    for col, ms in enumerate(multisets):
        # Distinct permutations of ms for efficiency
        distinct_perms = set(permutations(ms))
        vals = np.zeros(len(idx_tuples), dtype=float)
        for p in distinct_perms:
            term = np.ones(len(idx_tuples), dtype=float)
            for copy_idx, feat_idx in enumerate(p):
                v_indices = [t[copy_idx] for t in idx_tuples]
                term *= feat_1[v_indices, feat_idx]
            vals += term
        M_full[:, col] = vals / len(distinct_perms)

    # Diagonal rows: x^(1) = x^(2) = ... = x^(k) = x
    diag_rows = [sum(v * (num_v ** (k - 1 - r)) for r in range(k)) for v in range(num_v)]
    M_diag = M_full[diag_rows]
    return verts_1, multisets, M_full, M_diag


def k_copy_basis_distance(M_full, M_diag, target_a, bounded=True):
    """Minimise the largest error on repeated strings.

    With bounded=True the inequalities apply to all tuples of strings.
    The objective still compares values only on repeated strings.
    """
    n_vars = M_diag.shape[1]
    n_diag = M_diag.shape[0]
    # Variables: [coeffs (n_vars), t (1)]
    A_ub = np.vstack(
        [
            np.column_stack([M_diag, -np.ones(n_diag)]),
            np.column_stack([-M_diag, -np.ones(n_diag)]),
        ]
    )
    b_ub = np.concatenate([target_a, -target_a])
    if bounded:
        n_full = M_full.shape[0]
        A_ub = np.vstack(
            [
                A_ub,
                np.column_stack([M_full, np.zeros(n_full)]),
                np.column_stack([-M_full, np.zeros(n_full)]),
            ]
        )
        b_ub = np.concatenate([b_ub, np.ones(n_full), np.ones(n_full)])
    c = np.zeros(n_vars + 1)
    c[-1] = 1.0
    sol = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    assert sol.success, sol.message
    return float(sol.fun), sol.x[:-1]


def relevant_count(verts, a):
    n = verts.shape[1]
    cnt = 0
    for bit in range(n):
        flipped = np.arange(len(verts)) ^ (1 << (n - 1 - bit))
        if np.any(a != a[flipped]):
            cnt += 1
    return cnt


def check_exact_boolean_realizability():
    out = {}
    # 1. Exhaustive check on n=2, 3 for k=1, 2, 3
    for n in (2, 3):
        out[f"n={n}"] = {}
        for k in (1, 2, 3):
            if n == 3 and k == 3:
                # The largest case has 512 input tuples and 20 basis terms.
                pass
            verts, ms, M_full, M_diag = multiaffine_basis_eval(n, k)
            # Test all balanced functions on n bits
            best_unbounded = {}
            best_bounded = {}
            exact_realizable_by_r = {}
            num_v = len(verts)
            for idx in combinations(range(num_v), num_v // 2):
                a = -np.ones(num_v)
                a[list(idx)] = 1.0
                r = relevant_count(verts, a)
                du, _ = k_copy_basis_distance(M_full, M_diag, a, bounded=False)
                db, _ = k_copy_basis_distance(M_full, M_diag, a, bounded=True)
                best_unbounded[r] = min(best_unbounded.get(r, 10.0), du)
                best_bounded[r] = min(best_bounded.get(r, 10.0), db)
                if db < 1e-8:
                    exact_realizable_by_r[r] = exact_realizable_by_r.get(r, 0) + 1
            out[f"n={n}"][f"k={k}"] = {
                "min_basis_dist_unbounded": {
                    str(r): round(v, 8) for r, v in sorted(best_unbounded.items())
                },
                "min_basis_dist_physical": {
                    str(r): round(v, 8) for r, v in sorted(best_bounded.items())
                },
                "num_exact_physical_D0_balanced": {
                    str(r): v for r, v in sorted(exact_realizable_by_r.items())
                },
            }

    # 2. Compare majority, the multiplexer and parity on three inputs.
    verts3, ms3_1, Mf3_1, Md3_1 = multiaffine_basis_eval(3, 1)
    _, ms3_2, Mf3_2, Md3_2 = multiaffine_basis_eval(3, 2)
    _, ms3_3, Mf3_3, Md3_3 = multiaffine_basis_eval(3, 3)

    maj3 = np.sign(verts3.sum(axis=1))
    mux3 = np.where(verts3[:, 0] > 0, verts3[:, 1], verts3[:, 2])
    par3 = verts3[:, 0] * verts3[:, 1] * verts3[:, 2]

    named = {}
    for name, fn in [("Maj_3", maj3), ("MUX_3 (Fredkin)", mux3), ("Parity_3", par3)]:
        named[name] = {}
        for k, (Mf, Md) in [(1, (Mf3_1, Md3_1)), (2, (Mf3_2, Md3_2)), (3, (Mf3_3, Md3_3))]:
            du, _ = k_copy_basis_distance(Mf, Md, fn, bounded=False)
            db, _ = k_copy_basis_distance(Mf, Md, fn, bounded=True)
            named[name][f"k={k}"] = {
                "unbounded_basis_err": round(du, 8),
                "physical_basis_err": round(db, 8),
            }
    out["named_n3"] = named

    # 3. Screen all 12,870 balanced functions on four bits by degree.
    # Repeating x on both copies gives a polynomial of degree at most two.
    verts4 = np.array(list(product([-1, 1], repeat=4)), dtype=float)
    # Build Walsh basis for n=4
    walsh_deg_le_2 = [np.ones(16)]
    for i in range(4):
        walsh_deg_le_2.append(verts4[:, i])
    for i, j in combinations(range(4), 2):
        walsh_deg_le_2.append(verts4[:, i] * verts4[:, j])
    W2 = np.column_stack(walsh_deg_le_2)  # 16 x 11, orthogonal columns of norm^2 = 16
    P_deg2 = (W2 @ W2.T) / 16.0

    deg2_balanced_by_r = {}
    deg2_examples_r4 = []
    for idx in combinations(range(16), 8):
        a = -np.ones(16)
        a[list(idx)] = 1.0
        if np.max(np.abs(a - P_deg2 @ a)) < 1e-10:
            r = relevant_count(verts4, a)
            deg2_balanced_by_r[r] = deg2_balanced_by_r.get(r, 0) + 1
            if r == 4 and len(deg2_examples_r4) < 5:
                deg2_examples_r4.append(a.copy())

    # Fit up to five examples with four relevant variables.
    _, ms4_2, Mf4_2, Md4_2 = multiaffine_basis_eval(4, 2)
    r4_k2_physical_checks = []
    for a in deg2_examples_r4:
        db, coeff = k_copy_basis_distance(Mf4_2, Md4_2, a, bounded=True)
        r4_k2_physical_checks.append(round(db, 8))

    out["n=4_k=2_exhaustive_deg2_balanced"] = {
        "count_by_r": {str(r): c for r, c in sorted(deg2_balanced_by_r.items())},
        "sample_r4_physical_errors": r4_k2_physical_checks,
    }
    return out


def check_dequantization_spot():
    """Compare a two-copy probability before and after dephasing the input.

    The discrepancies give lower bounds on ambiguity. The sample includes
    each pair (rho, dephased rho), so the reported inequality checks
    internal consistency of this sample only.
    """
    rng = np.random.default_rng(2026)
    n = 2
    d = 1 << n
    # Build Z_1, Z_2
    Z = np.diag([1.0, -1.0])
    I2 = np.eye(2)
    Z1 = np.kron(Z, I2)
    Z2 = np.kron(I2, Z)

    # Random coherent 2-copy effect 0 <= Q <= I on 4 qubits (16x16)
    H = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
    H = (H + H.conj().T) / 2
    evals, evecs = np.linalg.eigh(H)
    evals01 = 1.0 / (1.0 + np.exp(-evals))
    Q = (evecs * evals01) @ evecs.conj().T
    Q_deph = np.diag(np.diag(Q).real)

    # Sample 300 random 2-qubit density matrices, compare |q(rho) - q_deph(rho)|
    # against max equal-score discrepancy observed between rho and Z(rho)
    max_sim_diff = 0.0
    max_amb_coherent = 0.0
    max_amb_deph = 0.0
    for _ in range(300):
        G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = G @ G.conj().T
        rho /= np.trace(rho)
        rho_z = np.diag(np.diag(rho).real)
        # Dephasing preserves the two local Z scores.
        assert abs(np.trace(Z1 @ (rho - rho_z))) < 1e-13
        assert abs(np.trace(Z2 @ (rho - rho_z))) < 1e-13
        q_coh = np.trace(Q @ np.kron(rho, rho)).real
        q_dep = np.trace(Q_deph @ np.kron(rho, rho)).real
        q_coh_z = np.trace(Q @ np.kron(rho_z, rho_z)).real
        assert abs(q_dep - q_coh_z) < 1e-13
        diff = abs(q_coh - q_dep)
        max_sim_diff = max(max_sim_diff, diff)
        max_amb_coherent = max(max_amb_coherent, diff)

        # Construct diagonal partners with the same local Z scores.
        p = np.diag(rho_z).real
        # The direction (+1, -1, -1, +1) preserves both marginals.
        delta = np.array([1.0, -1.0, -1.0, 1.0])
        eps_max = min(p[1], p[2])
        eps_min = -min(p[0], p[3])
        for eps in (eps_min, eps_max):
            sig_z = np.diag(p + eps * delta)
            assert abs(np.trace(Z1 @ (rho_z - sig_z))) < 1e-13
            assert abs(np.trace(Z2 @ (rho_z - sig_z))) < 1e-13
            d_diag = abs(np.trace(Q_deph @ (np.kron(rho_z, rho_z) - np.kron(sig_z, sig_z))).real)
            max_amb_deph = max(max_amb_deph, d_diag)
            max_amb_coherent = max(
                max_amb_coherent,
                abs(np.trace(Q @ (np.kron(rho_z, rho_z) - np.kron(sig_z, sig_z))).real),
            )

    return {
        "max_sim_diff_observed": round(max_sim_diff, 8),
        "lower_bound_D2_coherent": round(max_amb_coherent, 8),
        "lower_bound_D2_dephased": round(max_amb_deph, 8),
        "bound_holds": bool(max_sim_diff <= max_amb_coherent + 1e-12),
    }


if __name__ == "__main__":
    res = check_exact_boolean_realizability()
    res["dequantization_spot_check"] = check_dequantization_spot()
    out_path = output_file()
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
