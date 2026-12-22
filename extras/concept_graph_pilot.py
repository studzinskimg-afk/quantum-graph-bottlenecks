"""Small deterministic test of concept correction. Run with Python 3, NumPy and SciPy.

This is a population calculation on four bits. There is no sampled training set,
downstream label, hardware noise, or claim of generalization or quantum advantage.
"""

from itertools import product, permutations

import numpy as np
from scipy.optimize import minimize

states = np.array(list(product([0, 1], repeat=4)))  # each row is a bit string


# The true concepts form a Markov chain. Each sensor flips independently.
def distribution(chain):
    bits = states[:, chain]
    equal = bits[:, 1:] == bits[:, :-1]
    prior = 0.5 * np.prod(np.where(equal, 0.80, 0.20), axis=1)
    correct = states[:, None, :] == states[None, :, :]
    joint = prior[:, None] * np.prod(np.where(correct, 0.75, 0.25), axis=2)
    assert np.isclose(joint.sum(), 1)
    return joint


default_joint = distribution(range(4))
scores = 0.25 + 0.5 * states
# Consider all directed couplings. Pairs in each of six rounds are disjoint.
pairs = [(0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)]
edges = pairs + [(j, i) for i, j in pairs]
n = len(edges)
src, dst = np.array(edges).T
flips = [np.arange(16) ^ (1 << (3 - j)) for i, j in edges]
signs = [(-1.0) ** (states[:, i] + states[:, j]) for i, j in edges]


def quantum(p, angles):
    """Output probabilities for one or more angle vectors. Shape (vectors, rows, 4)."""
    ket = np.sqrt(np.where(states[None, :, :], p[:, None, :], 1 - p[:, None, :]).prod(axis=2))[
        None, :, :
    ]
    for theta, flip, sign in zip(np.atleast_2d(angles).T, flips, signs):
        # exp(+i theta Z_i Y_j / 2), acting on real amplitudes.
        half = theta[:, None, None] / 2
        ket = np.cos(half) * ket + np.sin(half) * sign * ket[:, :, flip]
    return (ket**2) @ states


def classical(p, weights):
    """One simultaneous update of the log odds, with one weight per directed edge."""
    w = np.zeros((4, 4))
    w[src, dst] = weights
    odds_factor = np.exp((2 * p - 1) @ w)
    return p * odds_factor / (1 - p + p * odds_factor)


def objective(theta, kind, joint=default_joint):
    """Population Brier score per concept and its gradient, before any edits."""
    if kind == "quantum":
        shifts = np.eye(n) * np.pi / 2
        vals = quantum(scores, np.vstack([theta, theta + shifts, theta - shifts]))
        q = vals[0]
        jac = (vals[1 : n + 1] - vals[n + 1 :]) / 2
    else:
        q = classical(scores, theta)
        jac = ((2 * scores[:, src] - 1) * q[:, dst] * (1 - q[:, dst])).T[:, :, None]
        jac = jac * np.eye(4)[dst, None, :]
    err = q[None, :, :] - states[:, None, :]
    loss = np.einsum("ij,ijk,ijk->", joint, err, err) / 4
    grad = np.einsum("ij,ijk,ajk->a", joint, err, jac) / 2
    return loss, grad


def fit(kind, joint=default_joint):
    res = minimize(
        objective,
        np.zeros(n),
        args=(kind, joint),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10, "maxiter": 1000},
    )
    assert np.max(np.abs(res.jac)) < 1e-8, res.message
    return res.x


def risk(model, edited, joint=default_joint):
    """Average over a uniformly chosen revealed bit. Score only the other three."""
    total = 0.0
    for i in range(4):
        others = np.arange(4) != i
        for bit in [0, 1] if edited else [None]:
            p = scores.copy()
            mass = joint
            if edited:
                p[:, i] = bit
                mass = joint * (states[:, i, None] == bit)
            if model is None:  # Bayes estimator given the sensor readings and edit
                q = mass.T @ states / mass.sum(axis=0)[:, None]
            else:
                q = model(p)
            error = (q[None, :, :] - states[:, None, :])[:, :, others]
            total += np.einsum("ij,ijk,ijk->", mass, error, error) / 12
    return total


def check_quantum_inputs():
    """Equal single-site states can conceal a correlation visible to the circuit."""
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0, -1.0])
    eye = np.eye(4)
    generator = np.kron(z, y)
    u = (eye + 1j * generator) / np.sqrt(2)  # theta = pi/2
    concept = (eye - np.kron(np.eye(2), z)) / 2
    for sign in (1, -1):
        rho = (eye + sign * np.kron(z, x)) / 4
        after = u @ rho @ u.conj().T
        p = np.trace(concept @ rho).real
        q = np.trace(concept @ after).real
        np.testing.assert_allclose([p, q], [0.5, (1 - sign) / 2], atol=1e-14)
        print(f"Input sign {sign:+d}, second concept {p:.3f} -> {q:.3f}")


if __name__ == "__main__":
    check_quantum_inputs()
    # Verify a single directed edge and both loss gradients independently.
    p = np.random.default_rng(42).random((100, 4))
    i, j = edges[0]
    t = 0.72
    expected = p.copy()
    expected[:, j] = (
        0.5
        + (p[:, j] - 0.5) * np.cos(t)
        + (2 * p[:, i] - 1) * np.sqrt(p[:, j] * (1 - p[:, j])) * np.sin(t)
    )
    np.testing.assert_allclose(quantum(p, t * np.eye(n)[0])[0], expected, atol=1e-14)
    for name in ["classical", "quantum"]:
        v = np.linspace(-0.2, 0.34, n)
        h = 1e-5
        fd = np.array(
            [
                (objective(v + h * b, name)[0] - objective(v - h * b, name)[0]) / (2 * h)
                for b in np.eye(n)
            ]
        )
        err = max(abs(objective(v, name)[1] - fd))
        assert err < 1e-8
        print(name, "maximum absolute gradient error", err)
    wc = fit("classical")
    wq = fit("quantum")
    models = [
        ("Sensor alone", lambda p: p),
        ("Classical", lambda p: classical(p, wc)),
        ("Quantum", lambda p: quantum(p, wq)[0]),
        ("Bayes optimum", None),
    ]
    print("Model           Before       After      Reduction")
    for label, model in models:
        before, after = risk(model, False), risk(model, True)
        print(f"{label:14s} {before:.8f}   {after:.8f}   {before - after:.8f}")
    print("Edges (zero-based), classical weights, and quantum angles in radians")
    for edge, a, b in zip(edges, wc, wq):
        print(edge, f"{a:.6f}", f"{b:.6f}")

    # Hold the gate order fixed and vary the hidden chain. Reversals of a chain
    # are equivalent, so there are 12 distinct placements of the true edges.
    results = []
    for chain in permutations(range(4)):
        if chain[0] > chain[-1]:
            continue
        joint = distribution(chain)
        theta = fit("quantum", joint)
        truth = {frozenset(pair) for pair in zip(chain, chain[1:])}
        ranked = np.argsort(abs(theta))[-6:]
        recovered = all(frozenset(edges[idx]) in truth for idx in ranked)
        weights = fit("classical", joint)

        def qmodel(p):
            return quantum(p, theta)[0]

        def cmodel(p):
            return classical(p, weights)

        results.append(
            (
                risk(qmodel, False, joint),
                risk(qmodel, True, joint),
                recovered,
                risk(cmodel, False, joint),
                risk(cmodel, True, joint),
            )
        )
    results = np.array(results)
    print("Quantum mean over 12 placements (before, after):", results[:, :2].mean(axis=0))
    print("Minimum and maximum after:", results[:, 1].min(), results[:, 1].max())
    print("All six nearest-neighbor directions in top six:", int(sum(results[:, 2])), "/ 12")
    print("Classical mean over 12 placements (before, after):", results[:, 3:5].mean(axis=0))
    print(
        "Placements where classical risk is lower after the edit:",
        int(sum(results[:, 4] < results[:, 1])),
        "/ 12",
    )
