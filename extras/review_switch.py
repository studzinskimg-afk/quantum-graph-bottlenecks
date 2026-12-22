"""Check four switching examples using standard-library integer arithmetic.

The twelve-site calculation uses sign flips and cyclic shifts to
group equivalent inputs, then maximises over the third string.
The other checks cover a five-cycle, a cubic Boolean function and
the matrix that exchanges the two parity sectors.
"""

from _output import output_file
from collections import Counter
from itertools import product, permutations
from operator import add
import json


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def signs(n):
    return list(product((1, -1), repeat=n))


def scalar_histogram(hist):
    return {str(k): v for k, v in sorted(hist.items())}


def conference():
    # Label rows by residues modulo 11 and add one final row for infinity.
    # Counting square roots gives the quadratic character after subtracting one.
    q = 11
    indices = range(q + 1)
    roots = Counter(i * i % q for i in range(q))
    rows = [[roots[(i - j) % q] - 1 for j in range(q)] + [-1] for i in range(q)]
    rows.append([1] * q + [0])
    for i, j in product(indices, repeat=2):
        assert rows[i][j] == -rows[j][i]
        assert dot(rows[i], rows[j]) == q * (i == j)

    # Symmetric tensor from the cubic monomial expansion. Build each
    # coefficient directly. Its indices belong to x, y and z respectively.
    def coeff(i, j, k):
        a, b, c = rows[i][j], rows[j][k], rows[k][i]
        return -(a * b + b * c + c * a) - 3 * (i == j == k)

    # Field translations preserve all entries. Each free infinity
    # coordinate is fixed to +1 by a separate global reversal of x or y.
    shift = [(i + 1) % q for i in range(q)] + [q]
    assert all(rows[i][j] == rows[shift[i]][shift[j]] for i, j in product(indices, repeat=2))
    tensor = [[tuple(coeff(i, j, k) for i in indices) for k in indices] for j in indices]
    hist = Counter()
    orbits = Counter()
    triples = Counter()
    for seq in signs(q):
        orbit = {seq[h:] + seq[:h] for h in range(q)}
        if seq != min(orbit):
            continue
        multiplicity = len(orbit)
        orbits[multiplicity] += 1
        x = seq + (1,)
        # For this x, start with y=all +, then independently allow
        # y_j=-1 for one more j, by adding minus twice row j.
        slices = [[dot(x, v) for v in column] for column in tensor]
        contractions = [tuple(map(sum, zip(*slices)))]
        for row in slices[:-1]:
            delta = [-2 * a for a in row]
            contractions += [tuple(map(add, vec, delta)) for vec in contractions]
        assert len(contractions) == 1 << q
        for vec in contractions:
            # Each sign of z can independently match its coefficient. The
            # largest absolute sum therefore equals the sum of absolute values.
            hist[sum(map(abs, vec))] += multiplicity
        # In this ordering, the jth binary digit records y_j=-1.
        diag_index = sum((seq[j] < 0) << j for j in range(q))
        diagonal = dot(x, contractions[diag_index])
        triples[diagonal] += multiplicity
        triples[-diagonal] += multiplicity
    assert sum(hist.values()) == 1 << (2 * q)
    assert sum(triples.values()) == 1 << (q + 1)
    assert max(hist) == 360
    # Directly check the proposed switching contexts, both endpoints.
    switches = []
    for i in indices:
        values = []
        for v in (-1, 1):
            x = rows[i].copy()
            x[i] = v
            values.append(3 * sum(b * (dot(x, row) ** 2 - 1) for b, row in zip(x, rows)))
        assert values == [-360, 360]
        switches.append(values)
    return dict(
        order=q + 1,
        gram_factor=q,
        x_orbits_by_length=scalar_histogram(orbits),
        representatives=sum(orbits.values()) << q,
        reduced_pairs=sum(hist.values()),
        full_ordered_triples=1 << (3 * (q + 1)),
        numerator_abs_max=max(hist),
        max_count_sign_reduced=hist[max(hist)],
        norm_histogram=scalar_histogram(hist),
        full_diagonal_histogram=scalar_histogram(triples),
        switches=switches,
    )


def cycle():
    vs = signs(5)

    def coeff(x):
        return [x[(i + 1) % 5] + x[(i - 1) % 5] - x[(i + 2) % 5] - x[(i - 2) % 5] for i in range(5)]

    data = [[dot(coeff(x), y) for y in vs] for x in vs]
    assert max(abs(u) for row in data for u in row) == 8
    diagonal = [data[i][i] for i in range(32)]
    responses = [
        max(abs(v - diagonal[i ^ (1 << j)]) for i, v in enumerate(diagonal)) for j in range(5)
    ]
    defects = [
        sum(abs(data[i][j]) < 8 for i in range(32) for j in range(i + s, 32)) for s in (0, 1)
    ]
    assert responses == [16] * 5 and defects == [418, 406]
    return dict(
        denominator=8,
        diagonal_histogram=scalar_histogram(Counter(diagonal)),
        max_abs_differences=responses,
        defect_ranks=defects,
    )


def cubic():
    def function(x):
        s, t, a, b, c, d, e, f, g, h = x
        return ((s + t) * ((a + b) * e + (a - b) * f) + (s - t) * ((c + d) * g + (c - d) * h)) // 4

    entries = [function(x) for x in signs(10)]
    changes = [
        sum(u != entries[i ^ (1 << j)] for i, u in enumerate(entries)) // 2
        for j in reversed(range(10))
    ]
    assert Counter(entries) == {-1: 512, 1: 512} and min(changes) > 0
    return dict(value_counts=scalar_histogram(Counter(entries)), changing_edges=changes)


def sign_exchanger():
    # Encode J3 by the integer matrix D=3*sqrt(2)*J3.
    basis = signs(3)
    D = [[0] * 8 for _ in basis]
    for s in (1, -1):
        extreme = basis.index((s,) * 3)
        idx = [i for i, x in enumerate(basis) if sum(x) == s]
        opp = [i for i, x in enumerate(basis) if sum(x) == -s]
        for j, a, b in zip(idx, [3, -3, 0], [1, 1, -2]):
            D[extreme][j] += a
            D[j][extreme] += a
            for i in opp:
                D[i][j] += b
                D[j][i] += b
    action = [
        [basis.index(tuple(x[k] for k in pi)) for x in basis] for pi in permutations(range(3))
    ]
    for i, j in product(range(8), repeat=2):
        assert D[i][j] == D[j][i]
        assert dot(D[i], D[j]) == 18 * (i == j)
        assert not D[i][j] or (basis[i].count(1) - basis[j].count(1)) % 2 == 1
        assert sum(D[p[i]][p[j]] for p in action) == 0
    return dict(D=D, square_factor=18, twirl_sum_max_abs=0, commutator_plus_max_abs=0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    result = dict(conference12=conference(), cycle5=cycle(), boolean10=cubic(), J3=sign_exchanger())
    output_file().write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: result["conference12"][k]
            for k in (
                "representatives",
                "reduced_pairs",
                "numerator_abs_max",
                "max_count_sign_reduced",
                "full_diagonal_histogram",
            )
        }
    )
