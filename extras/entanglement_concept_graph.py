"""Explore purity contrasts for Bell pairs and an eight-site ring.

Part 1 compares two sampling methods at fixed copy budgets. Part 2
computes ground-state properties for nine values of the transverse
field h1, with h2 fixed at zero. The same periodic Hamiltonian appears
in the paper on a denser grid. This small example describes finite
systems and does not establish a phase transition.
"""

from _output import output_file
import json
import numpy as np
from scipy.sparse import csr_matrix, eye as speye, kron as spkron
from scipy.sparse.linalg import eigsh


def sample_bell_pauli_outcomes(rng, m, T):
    """Measure m Bell pairs in independent random Pauli bases on T copies.

    Each row contains 2m qubits. Qubit k pairs with m+k for 0 <= k < m.
    The basis labels 0, 1, 2 denote X, Y, Z. The outcomes are bits.
    """
    bases = rng.integers(0, 3, size=(T, 2 * m))
    outcomes = np.zeros((T, 2 * m), dtype=np.int8)
    sA = rng.integers(0, 2, size=(T, m), dtype=np.int8)
    sB_indep = rng.integers(0, 2, size=(T, m), dtype=np.int8)
    bA = bases[:, :m]
    bB = bases[:, m:]
    same = bA == bB
    # Equal X or Z bases give equal bits. Equal Y bases give opposite
    # bits. Different bases give independent bits.
    sB_corr = np.where(bA == 1, 1 - sA, sA)
    outcomes[:, :m] = sA
    outcomes[:, m:] = np.where(same, sB_corr, sB_indep)
    return bases, outcomes


def sample_mixed_pauli_outcomes(rng, m, T):
    bases = rng.integers(0, 3, size=(T, 2 * m))
    outcomes = rng.integers(0, 2, size=(T, 2 * m), dtype=np.int8)
    return bases, outcomes


def shadow_purity_u_stat(bases, outcomes, cols):
    """Estimate subsystem purity using pairs of independent Pauli snapshots."""
    T = bases.shape[0]
    b = bases[:, cols]  # (T, L)
    s = outcomes[:, cols]  # (T, L)
    # Sum over unordered pairs of shots, taking products across qubits.
    total = 0.0
    for i in range(T - 1):
        same_b = b[i + 1 :] == b[i]
        same_s = s[i + 1 :] == s[i]
        # K = 5 if same_b & same_s, -4 if same_b & ~same_s, 0.5 if ~same_b
        K = np.where(same_b, np.where(same_s, 5.0, -4.0), 0.5)
        total += np.sum(np.prod(K, axis=1))
    return float(2.0 * total / (T * (T - 1)))


def run_scaling_and_noise_benchmark():
    """Compare Bell pairs with the maximally mixed state for m=1 through 5.

    Both methods threshold the estimated contrast Delta = c_uv - c_v
    at zero and at 0.2. Accuracy weights the two hypotheses equally.
    The shadow estimate also reports mean absolute error on Bell inputs.
    """
    rng = np.random.default_rng(202612)
    results = {"by_m": [], "noise_threshold_theory": {}}

    # The Bell contrast changes sign when the noisy edge purity
    # ((1 + 3*(1-p)^4)/4)^m equals the node purity 2^(-m).
    p_ent_bell = 1.0 - (1.0 / 3.0) ** 0.25
    # The other thresholds refer to the Haar problem in the paper.
    # The first concerns the sign of the witness. The second compares
    # the record cost exponent with the single-copy lower bound.
    p_ent_haar = 1.0 - np.sqrt((2.0 * np.sqrt(2.0) - 1.0) / 3.0)
    p_exp_adv_haar = 1.0 - np.sqrt((2.0**1.75 - 1.0) / 3.0)
    results["noise_threshold_theory"] = {
        "bell_pair_witness_p_max": round(float(p_ent_bell), 6),
        "haar_ensemble_witness_p_max": round(float(p_ent_haar), 6),
        "haar_ensemble_exp_advantage_p_max": round(float(p_exp_adv_haar), 6),
    }

    # Use 160 trials for each hypothesis at each size and copy budget.
    n_trials = 160
    for m in (1, 2, 3, 4, 5):
        true_delta_ent = 1.0 - 2.0 ** (-m)
        true_delta_mix = 2.0 ** (-2 * m) - 2.0 ** (-m)
        entry = {
            "m": m,
            "n_qubits": 2 * m,
            "true_delta_entangled": true_delta_ent,
            "true_delta_mixed": true_delta_mix,
            "budgets": {},
        }
        for T in (20, 60, 200, 600):
            # Each of the T clean copies gives one random Pauli snapshot.
            acc_shadow_0 = 0
            acc_shadow_m = 0
            err_shadow_ent = []
            for _ in range(n_trials):
                b1, s1 = sample_bell_pauli_outcomes(rng, m, T)
                d1 = shadow_purity_u_stat(b1, s1, slice(0, 2 * m)) - shadow_purity_u_stat(
                    b1, s1, slice(m, 2 * m)
                )
                err_shadow_ent.append(abs(d1 - true_delta_ent))
                b0, s0 = sample_mixed_pauli_outcomes(rng, m, T)
                d0 = shadow_purity_u_stat(b0, s0, slice(0, 2 * m)) - shadow_purity_u_stat(
                    b0, s0, slice(m, 2 * m)
                )
                acc_shadow_0 += int(d1 > 0.0) + int(d0 <= 0.0)
                acc_shadow_m += int(d1 > 0.2) + int(d0 <= 0.2)
            acc_shadow_0 /= 2 * n_trials
            acc_shadow_m /= 2 * n_trials

            # Split the T copies into T/4 fresh pairs for the edge and
            # T/4 for the node. Depolarisation acts before the swap test.
            K_pairs = T // 4
            swap_res = {}
            for p_noise in (0.0, 0.01, 0.03, 0.05):
                c_uv_ent = ((1.0 + 3.0 * (1.0 - p_noise) ** 4) / 4.0) ** m
                c_v_ent = 2.0 ** (-m)
                c_uv_mix = 2.0 ** (-2 * m)
                c_v_mix = 2.0 ** (-m)
                p_uv1 = (1.0 + c_uv_ent) / 2.0
                p_v1 = (1.0 + c_v_ent) / 2.0
                p_uv0 = (1.0 + c_uv_mix) / 2.0
                p_v0 = (1.0 + c_v_mix) / 2.0

                d1_hat = (2.0 * rng.binomial(K_pairs, p_uv1, size=n_trials) / K_pairs - 1.0) - (
                    2.0 * rng.binomial(K_pairs, p_v1, size=n_trials) / K_pairs - 1.0
                )
                d0_hat = (2.0 * rng.binomial(K_pairs, p_uv0, size=n_trials) / K_pairs - 1.0) - (
                    2.0 * rng.binomial(K_pairs, p_v0, size=n_trials) / K_pairs - 1.0
                )
                acc_2c_0 = float((np.sum(d1_hat > 0.0) + np.sum(d0_hat <= 0.0)) / (2 * n_trials))
                acc_2c_m = float((np.sum(d1_hat > 0.2) + np.sum(d0_hat <= 0.2)) / (2 * n_trials))
                swap_res[f"p={p_noise}"] = {
                    "acc_tau0": round(acc_2c_0, 4),
                    "acc_tau02": round(acc_2c_m, 4),
                    "signal_ent": round(c_uv_ent - c_v_ent, 5),
                }

            entry["budgets"][f"T={T}"] = {
                "shadow_acc_tau0": round(acc_shadow_0, 4),
                "shadow_acc_tau02": round(acc_shadow_m, 4),
                "shadow_mae_ent": round(float(np.mean(err_shadow_ent)), 4),
                "swap_2copy": swap_res,
            }
        results["by_m"].append(entry)
    return results


def build_cluster_ising_hamiltonian(n, h1, h2):
    """Build an open chain with ZXZ, X and ZZ terms.

    This optional helper is separate from the periodic benchmark below.
    """
    I2 = speye(2, format="csr", dtype=np.float64)
    X = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    Z = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))

    def op_at(ops_dict):
        res = csr_matrix(np.array([[1.0]]))
        for q in range(n):
            res = spkron(res, ops_dict.get(q, I2), format="csr")
        return res

    H = csr_matrix((1 << n, 1 << n), dtype=np.float64)
    for i in range(1, n - 1):
        H = H - op_at({i - 1: Z, i: X, i + 1: Z})
    if abs(h1) > 0:
        for i in range(n):
            H = H - h1 * op_at({i: X})
    if abs(h2) > 0:
        for i in range(n - 1):
            H = H - h2 * op_at({i: Z, i + 1: Z})
    return H


def partial_trace_pure(psi, n, keep):
    """Trace out the qubits outside keep and preserve the order of keep."""
    keep = list(keep)
    trace_out = [q for q in range(n) if q not in keep]
    tensor = psi.reshape([2] * n)
    perm = keep + trace_out
    tensor = np.transpose(tensor, perm).reshape(1 << len(keep), 1 << len(trace_out))
    return tensor @ tensor.conj().T


def run_cluster_ising_phase_benchmark(n=8):
    """Diagonalise the eight-site periodic chain at nine field strengths.

    Compare the two halves with the adjacent blocks B0=(0,1), B1=(2,3).
    For the adjacent blocks, replace B0 with the pure state |00> and
    check that the new joint purity equals the original purity of B1.
    """
    I2 = speye(2, format="csr", dtype=np.float64)
    X = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    Z = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))

    def op_at(ops_dict):
        res = csr_matrix(np.array([[1.0]]))
        for q in range(n):
            res = spkron(res, ops_dict.get(q, I2), format="csr")
        return res

    # Modulo indexing couples the first and last sites of the ring.
    def build_pbc_cluster_ising(h1, h2):
        H = csr_matrix((1 << n, 1 << n), dtype=np.float64)
        for i in range(n):
            H = H - op_at({(i - 1) % n: Z, i: X, (i + 1) % n: Z})
        if abs(h1) > 0:
            for i in range(n):
                H = H - h1 * op_at({i: X})
        if abs(h2) > 0:
            for i in range(n):
                H = H - h2 * op_at({i: Z, (i + 1) % n: Z})
        return H

    # In K_1 K_3 the two factors Z_2 cancel, leaving Z_0 X_1 X_3 Z_4.
    S_str = op_at({0: Z, 1: X, 3: X, 4: Z})
    X_avg = sum(op_at({i: X}) for i in range(n)) / n

    # Vary the transverse field h1 and keep the ZZ coupling h2 at zero.
    sweep_h1 = []
    max_reset_identity_err = 0.0
    blocks = [[0, 1], [2, 3], [4, 5], [6, 7]]
    for h1 in [0.0, 0.3, 0.6, 0.85, 1.0, 1.15, 1.5, 2.0, 2.5]:
        H = build_pbc_cluster_ising(h1, 0.0)
        evals, evecs = eigsh(H, k=2, which="SA")
        idx = int(np.argmin(evals))
        psi = evecs[:, idx]
        gap = float(np.sort(evals)[1] - np.min(evals))

        # Half-chain cut: u = {0,1,2,3}, v = {4,5,6,7}
        rho_v = partial_trace_pure(psi, n, [4, 5, 6, 7])
        c_v_half = float(np.real(np.trace(rho_v @ rho_v)))
        c_uv_half = 1.0  # pure global ground state
        delta_half = c_uv_half - c_v_half

        # Reduce to the adjacent blocks B0 and B1, then to B1 alone.
        rho_01 = partial_trace_pure(psi, n, [0, 1, 2, 3])
        rho_1 = partial_trace_pure(psi, n, [2, 3])
        c_01 = float(np.real(np.trace(rho_01 @ rho_01)))
        c_1 = float(np.real(np.trace(rho_1 @ rho_1)))
        # Discard B0 and prepare |00> independently of B1.
        proj00 = np.zeros((4, 4))
        proj00[0, 0] = 1.0
        rho_01_reset = np.kron(proj00, rho_1)
        c_01_after_reset = float(np.real(np.trace(rho_01_reset @ rho_01_reset)))
        max_reset_identity_err = max(max_reset_identity_err, abs(c_01_after_reset - c_1))
        delta_block = c_01 - c_01_after_reset

        # Record the mean X magnetisation and the four-site string.
        x_mean = float(np.real(psi.conj() @ (X_avg @ psi)))
        str_val = float(np.real(psi.conj() @ (S_str @ psi)))

        sweep_h1.append(
            {
                "h1": h1,
                "gap": round(gap, 4),
                "avg_X": round(x_mean, 4),
                "string_order": round(str_val, 4),
                "half_chain_c_v": round(c_v_half, 4),
                "half_chain_Delta": round(delta_half, 4),
                "block_c_01": round(c_01, 4),
                "block_c_1": round(c_1, 4),
                "block_Delta": round(delta_block, 4),
            }
        )

    return {
        "n_qubits": n,
        "max_reset_identity_err": max_reset_identity_err,
        "spt_to_paramagnet_sweep": sweep_h1,
    }


if __name__ == "__main__":
    out = {
        "part1_scaling_and_noise": run_scaling_and_noise_benchmark(),
        "part2_cluster_ising_spt": run_cluster_ising_phase_benchmark(n=8),
    }
    output_file().write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
