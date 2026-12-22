"""Reproduce the two-qubit example from the paper using exact probabilities.

Run from the project root with `python examples/bottleneck.py`.
The columns follow the definitions in docs/first-experiment.md.
"""

import numpy as np


# The tensor product lists the source i first and the target j second.
# Matrices use the basis 00, 01, 10, 11 in that order.
I2, I4 = np.eye(2), np.eye(4)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
ONE = np.diag([0, 1])  # Projector for the outcome 1.
N_I = np.kron(ONE, I2)
N_J = np.kron(I2, ONE)
ZX = np.kron(Z, X)
ZY = np.kron(Z, Y)


def encode(c_i, c_j):
    """Prepare a fresh product state from two classical scores (Eq. 3)."""
    source = np.sqrt([1 - c_i, c_i])
    target = np.sqrt([1 - c_j, c_j])
    psi = np.kron(source, target)
    return np.outer(psi, psi.conj())


def reset(rho, bit):
    """Discard i, preserve the marginal of j and insert the chosen bit (Eq. 4)."""
    # Split the row and column indices into i, j, i', j'. Sum over i = i'.
    target = rho.reshape(2, 2, 2, 2).trace(axis1=0, axis2=2)
    source = np.diag([1 - bit, bit])
    return np.kron(source, target)


def expectation(rho, observable):
    """Average of a measurement, calculated directly from the density matrix."""
    return float(np.real_if_close(np.trace(observable @ rho)))


def q_j(rho, theta):
    """Apply the gate of Eq. 6 and compute the probability of reading 1 on j."""
    gate = np.cos(theta / 2) * I4 + 1j * np.sin(theta / 2) * ZY
    after = gate @ rho @ gate.conj().T
    return expectation(after, N_J)


def derivative(rho, theta):
    """Differentiate the probability by shifting this one gate angle."""
    return (q_j(rho, theta + np.pi / 2) - q_j(rho, theta - np.pi / 2)) / 2


def measure(rho):
    """Report the input scores, one correlation, the output and its slope."""
    return np.array(
        [
            expectation(rho, N_I),
            expectation(rho, N_J),
            expectation(rho, ZX),
            q_j(rho, np.pi / 2),
            derivative(rho, 0),
        ]
    )


def main():
    plus = (I4 + ZX) / 4
    minus = (I4 - ZX) / 4
    cases = [
        ("rho+", plus, [0.5, 0.5, 1, 0, -0.5]),
        ("rho-", minus, [0.5, 0.5, -1, 1, 0.5]),
        ("encode 0", encode(0, 0.5), [0, 0.5, 1, 0, -0.5]),
        ("encode 1", encode(1, 0.5), [1, 0.5, -1, 1, 0.5]),
        ("reset 0", reset(plus, 0), [0, 0.5, 0, 0.5, 0]),
        ("reset 1", reset(plus, 1), [1, 0.5, 0, 0.5, 0]),
    ]
    print("input        c_i    c_j   <ZX>    q_j  slope")
    for label, rho, expected in cases:
        values = measure(rho)
        np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0)
        # Round only for display and suppress negative zero.
        print(f"{label:<10}" + "".join(f"{v + 0.0:7.2f}" for v in values.round(2)))


if __name__ == "__main__":
    main()
