"""Small independent checks of the reset examples, angle bound and derivatives.

Single-process standard-library code. The exact proofs do not depend on these checks.
Computational basis bit i uses mask 1<<i. Gates act from left to right in lists.
"""

from _paths import result_path
from itertools import permutations, product
from math import acos, cos, prod, sin, sqrt, pi
from time import process_time
import json

start = process_time()
n = 3
d = 1 << n
c = (0.13, 0.71, 0.47)
edges = [(0, 2, 0.37), (1, 2, -0.49), (2, 1, 0.53), (1, 0, -0.17)]


def z(k, i):
    return -1 if k & (1 << i) else 1


def psi(c):
    return [sqrt(prod(v if z(k, i) == -1 else 1 - v for i, v in enumerate(c))) for k in range(d)]


def evolve(vec, circuit):
    q = list(vec)
    for i, j, t in circuit:
        a, b = cos(t / 2), sin(t / 2)
        for k in range(d):
            if z(k, j) == 1:
                l = k | (1 << j)
                u, v = q[k], q[l]
                q[k], q[l] = a * u + z(k, i) * b * v, a * v - z(k, i) * b * u
    return q


def prob(vec, cir, j):
    return sum(a * a for k, a in enumerate(evolve(vec, cir)) if z(k, j) == -1)


def observable(cir, j):
    cols = [evolve([int(k == l) for l in range(d)], cir) for k in range(d)]
    return [[sum(z(k, j) * u[k] * v[k] for k in range(d)) for v in cols] for u in cols]


def check_norm(a, bound):
    # For symmetric a, both bound*I +/- a must be positive semidefinite.
    # Check via positive-definiteness of shifted matrices using Cholesky.
    size = len(a)
    for sign in (-1, 1):
        m = [[0.0] * size for _ in range(size)]
        for k in range(size):
            for l in range(k + 1):
                v = sign * a[k][l] + (bound + 1e-11) * (k == l)
                v -= sum(m[k][p] * m[l][p] for p in range(l))
                if l == k:
                    assert v > 0, (a, bound, v)
                    m[k][l] = sqrt(v)
                else:
                    m[k][l] = v / m[l][l]


def shifted(cir, s, h):
    return [(i, j, t + h * (r == s)) for r, (i, j, t) in enumerate(cir)]


def response_matrix(a, i):
    ix = [k for k in range(d) if z(k, i) > 0]
    return [[(a[k][l] - a[k ^ (1 << i)][l ^ (1 << i)]) / 2 for l in ix] for k in ix]


def minus_diagonal(a, j, coeff):
    return [[a[k][l] - coeff * z(k, j) * (k == l) for l in range(d)] for k in range(d)]


def triple(x):
    return tuple(
        1 if sum(u * v for u, v in zip(x, y)) > 0 else -1
        for y in ((1, 1, 1), (1, 1, -1), (1, -1, 1))
    )


cube = list(product((1, -1), repeat=3))
table = [triple(x) for x in cube]
assert set(table) == set(cube)
for i, j in product(range(3), repeat=2):
    assert any(
        triple(x)[j] != triple(tuple(-u if k == i else u for k, u in enumerate(x)))[j] for x in cube
    )

graderr = 0.0
fd_err = 0.0
for s, (i, j, t) in enumerate(edges):

    def f(h):
        return prob(psi(c), shifted(edges, s, h), j)

    shift_grad = (f(pi / 2) - f(-pi / 2)) / 2
    fd_err = max(fd_err, abs(shift_grad - (f(1e-5) - f(-1e-5)) / 2e-5))

    def g(h):
        return prob(psi(c), [(i, j, h)], j)

    expected = (2 * c[i] - 1) * sqrt(c[j] * (1 - c[j]))
    graderr = max(graderr, abs((g(pi / 2) - g(-pi / 2)) / 2 - expected))
assert graderr < 1e-13 and fd_err < 1e-9

resp_err = 0.0
stars = ((0.37, -0.49), (0.37, pi - 0.49), (0.91, 1.08), (pi / 2, 0.0), (0.0, 0.0))
for angles in stars:
    star = [(i, 2, t) for i, t in enumerate(angles)]
    a = observable(star, 2)
    for i, t in enumerate(angles):
        m = response_matrix(a, i)
        for k, l in product(range(len(m)), repeat=2):
            val = sum(m[k][p] * m[p][l] for p in range(len(m)))
            resp_err = max(resp_err, abs(val - sin(t) ** 2 * (k == l)))
    cs = [cos(sum(z(k, i) * t for i, t in enumerate(angles))) for k in range(4)]
    opt = max(min(cs), min(0.0, max(cs)))
    check_norm(minus_diagonal(a, 2, opt), sqrt(1 - opt * opt))
assert resp_err < 1e-13

count = 0
for order in permutations(edges):
    for j in range(n):
        for offset in (0.0, pi):
            cir = [(u, v, t + offset * (u == 0)) for u, v, t in order]
            theta = sum(acos(abs(cos(t))) for u, v, t in cir if j == v)
            eps = prod(1 if cos(t) >= 0 else -1 for u, v, t in cir if j == v)
            assert theta < pi / 2
            check_norm(minus_diagonal(observable(cir, j), j, eps * cos(theta)), sin(theta))
            count += 1
        t = -0.003
        a = observable([(u, v, w * t) for u, v, w in order], j)
        m = minus_diagonal(a, j, 1)
        for k in range(d):
            m[k][k ^ (1 << j)] -= t * sum(w * z(k, u) for u, v, w in order if j == v)
        check_norm(m, (abs(t) * sum(abs(w) for u, v, w in order)) ** 2 / 2)

out = dict(
    inputs=cube,
    outputs=table,
    angle_bound_checks=count,
    ordered_remainder_checks=count // 2,
    stars=stars,
    max_reset_square_error=resp_err,
    max_gradient_at_zero_error=graderr,
    max_finite_difference_error=fd_err,
    cpu_seconds=process_time() - start,
)
result_path("gradients").write_text(json.dumps(out, indent=2) + "\n")
print(out)
