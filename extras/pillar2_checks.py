"""Check a four-input circuit and a three-copy Hadamard construction.

The last experiment uses linear programming to search for simultaneous
two-copy switches. It samples some coefficient signs, so its best values
are numerical examples. The paper's upper bounds use separate arguments.
"""

from _output import output_file
import json
from itertools import product
import numpy as np
from scipy.optimize import linprog


def sylvester_hadamard(m):
    """Return m x m Sylvester Hadamard matrix (m must be power of 2)."""
    H = np.array([[1.0]])
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    return H


def verify_f4_unitary():
    """Compare the circuit with its sign formula on all 256 basis inputs."""
    # Bits 0 to 3 belong to the first copy and bits 4 to 7 to the second.
    # Writing each bit b as 1 - 2b gives the two sign strings x and y.
    N = 256

    # Store the permutation as a list of output indices.
    # The gates act in chronological order on each input.
    def apply_U(idx):
        bits = [(idx >> (7 - b)) & 1 for b in range(8)]
        # G1: CNOT(5 -> 6)
        bits[6] ^= bits[5]
        # G2: Fredkin(ctrl=6, swap 0 and 3)
        if bits[6] == 1:
            bits[0], bits[3] = bits[3], bits[0]
        # G3: CNOT(5 -> 0)
        bits[0] ^= bits[5]
        out = 0
        for b in bits:
            out = (out << 1) | b
        return out

    perm = [apply_U(k) for k in range(N)]
    assert len(set(perm)) == N, "Not a unitary permutation!"
    # The first output bit gives the diagonal of U^dagger Z_0 U.
    max_err = 0.0
    for k in range(N):
        bits = [(k >> (7 - b)) & 1 for b in range(8)]
        z = [1 - 2 * b for b in bits]  # +1 for |0>, -1 for |1>
        x1, x2, x3, x4, y1, y2, y3, y4 = z
        out_bit0 = (perm[k] >> 7) & 1
        actual = 1 - 2 * out_bit0
        expected = x1 * (y2 + y3) / 2.0 + x4 * (y2 - y3) / 2.0
        max_err = max(max_err, abs(actual - expected))
    assert max_err < 1e-12, f"Mismatch {max_err}"

    # For each input i, fix all other signs and compare the two resets.
    # The factor 1/2 converts a sign difference to a probability difference.
    def a(z):
        return (z[0] * (z[1] + z[2]) + z[3] * (z[1] - z[2])) / 2.0

    responses = []
    for i in range(4):
        best = 0.0
        for other in product([-1.0, 1.0], repeat=3):
            zp = list(other)
            zm = list(other)
            zp.insert(i, 1.0)
            zm.insert(i, -1.0)
            best = max(best, abs(a(zp) - a(zm)) / 2.0)
        responses.append(best)
    return {"max_heisenberg_err": max_err, "responses": responses}


def verify_hadamard_parseval_3copy():
    """Verify B_0 = (1/m^2) sum_{i=1}^m x_i^(1) (v_i . w^(2)) (v_i . w^(3)) for m=2,4."""
    results = {}
    for m in (2, 4):
        H = sylvester_hadamard(m)  # rows are v_1, ..., v_m
        # Enumerate all choices of w on copies two and three.
        verts = np.array(list(product([-1.0, 1.0], repeat=m)))  # (2^m, m)
        # Inner products V = verts @ H.T -> shape (2^m, m), entry (a, i) = w_a . v_i
        V = verts @ H.T
        # For fixed w2, w3, max over x1 in {-1,1}^m is (1/m^2) sum_i |V[w2,i] * V[w3,i]|
        absV = np.abs(V)
        gram_abs = (absV @ absV.T) / (m * m)
        max_norm = float(np.max(gram_abs))
        assert max_norm <= 1.0 + 1e-12, f"Norm exceeded 1: {max_norm}"

        # Check responses for all m source qubits i=0..m-1 with context w = v_i
        responses = []
        for i in range(m):
            w = H[i]  # context in {-1, 1}^m
            # a(x, w) = (1/m^2) sum_j x_j (v_j . w)^2 = x_i
            weights = ((H @ w) ** 2) / (m * m)
            # Flipping x_i changes a by 2 * weights[i] -> probability response = weights[i]
            responses.append(float(weights[i]))
        results[f"m={m}_n={2 * m}"] = {
            "max_op_norm_exhaustive": round(max_norm, 12),
            "num_perfect_switches": sum(abs(r - 1.0) < 1e-12 for r in responses),
            "source_responses": responses,
        }
    return results


def test_max_symmetric_k2_response(n):
    """Search for a large minimum response over all n sites.

    For each choice of signs the absolute values in the responses become
    linear. The search covers all normalised interaction signs with b=0
    and samples one choice of linear signs per interaction pattern.
    The reported value is the best found over both branches.
    """
    verts = np.array(list(product([-1.0, 1.0], repeat=n)), dtype=float)
    num_v = len(verts)
    # Use B(x,y) = b0 + b.(x+y)/2 + x^T M y with symmetric M.
    # Bound |B| by one for every pair of sign strings, including x != y.
    # Both the constant and the diagonal of M enter these constraints.
    pair_idx = [(i, j) for i in range(n) for j in range(i, n)]
    # Store b0, the n linear coefficients and the upper triangle of M.
    n_vars = 1 + n + len(pair_idx)
    # Five sites give 32 x 32 pairs of sign strings.
    rows = []
    for x in verts:
        for y in verts:
            row = [1.0]
            row.extend(0.5 * (x + y))
            for i, j in pair_idx:
                if i == j:
                    row.append(x[i] * y[i])
                else:
                    row.append(x[i] * y[j] + x[j] * y[i])
            rows.append(row)
    A_box = np.array(rows, dtype=float)  # (num_v^2, n_vars)
    A_ub = np.vstack([A_box, -A_box])
    b_ub = np.ones(2 * len(rows), dtype=float)

    # R_i = |b_i| + 2 sum_{j != i} |M_ij|. Symmetry gives a single
    # sign for M_ij in both rows i and j. Fixing signs lets us maximise
    # t subject to t <= R_i for each i.
    rng = np.random.default_rng(7)
    off_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    pair_to_col = {p: 1 + n + idx for idx, p in enumerate(pair_idx)}

    best_t = 0.0
    best_sol = None
    n_off = len(off_pairs)
    all_signs = list(product([-1.0, 1.0], repeat=n_off))
    # Flipping a coordinate in both strings changes the signs of its
    # incident interactions. Set the signs on (0,j) to +1, leaving
    # 8 patterns for n=4 and 64 for n=5.
    free_edges = [(i, j) for (i, j) in off_pairs if i > 0]
    for free_s in product([-1.0, 1.0], repeat=len(free_edges)):
        sig = {}
        for j in range(1, n):
            sig[(0, j)] = 1.0
        for e, s in zip(free_edges, free_s):
            sig[e] = s
        # None fixes b to zero. A sampled tau fixes the signs of b.
        for tau in [None, tuple(rng.choice([-1.0, 1.0], size=n))]:
            # Append the variable t, impose the chosen signs, then add
            # one response constraint per row.
            extra_A = []
            extra_b = []
            for e, s in sig.items():
                r_vec = np.zeros(n_vars + 1)
                r_vec[pair_to_col[e]] = -s
                extra_A.append(r_vec)
                extra_b.append(0.0)
            if tau is not None:
                for i in range(n):
                    r_vec = np.zeros(n_vars + 1)
                    r_vec[1 + i] = -tau[i]
                    extra_A.append(r_vec)
                    extra_b.append(0.0)
            for i in range(n):
                r_vec = np.zeros(n_vars + 1)
                r_vec[-1] = 1.0
                if tau is not None:
                    r_vec[1 + i] = -tau[i]
                for j in range(n):
                    if j == i:
                        continue
                    e = (min(i, j), max(i, j))
                    r_vec[pair_to_col[e]] = -2.0 * sig[e]
                extra_A.append(r_vec)
                extra_b.append(0.0)

            A_all = np.vstack(
                [
                    np.column_stack([A_ub, np.zeros(len(A_ub))]),
                    np.array(extra_A),
                ]
            )
            b_all = np.concatenate([b_ub, np.array(extra_b)])
            bounds = [(None, None)] * (n_vars + 1)
            if tau is None:
                for i in range(n):
                    bounds[1 + i] = (0.0, 0.0)
            c = np.zeros(n_vars + 1)
            c[-1] = -1.0
            sol = linprog(c, A_ub=A_all, b_ub=b_all, bounds=bounds, method="highs")
            if sol.success and (-sol.fun) > best_t:
                best_t = float(-sol.fun)
                best_sol = (sig.copy(), tau, sol.x[:-1].tolist())
    return {"n": n, "max_R_all_n_k2": round(best_t, 8)}


if __name__ == "__main__":
    out = {
        "f4_unitary": verify_f4_unitary(),
        "hadamard_parseval_3copy": verify_hadamard_parseval_3copy(),
        "k2_exhaustive_b0_n4": test_max_symmetric_k2_response(4),
        "k2_exhaustive_b0_n5": test_max_symmetric_k2_response(5),
    }
    output_file().write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
