# From the manuscript to the numbers

Start with the [installation instructions](../README.md#run-locally). All commands below run from the project root. For a first example use the [two-qubit exercise](first-experiment.md). The article is *Sufficiency limits and interventions in quantum graph concept bottlenecks*. Equation and figure numbers refer to the revision of 22 December 2026, following the third review round.

## What is being tested?

A concept predictor may release one bit, a vector of scores, or an entire history of measurements. **Sufficiency** means that any two inputs with equal declared scores give the same distribution for the released quantity. Requiring it for a whole record is stronger than requiring it for the final bit. A diagnostic log can reveal a hidden feature even if the classifier ignores it.

A **copy** is an independent preparation of the same state. On a noisy graph we draw the hidden state once and keep it fixed across preparations. A **pair** consumes two copies. A **switch** changes one input from 0 to 1 with all other inputs fixed during that comparison. For a perfect switch the output probability changes by one. Different inputs can require different settings of the other inputs.

## Find a calculation

Follow a script link to see how the value is computed or a data link to see a completed run. The same names under `build/results/` hold your local results.

| Question | Paper | Code and reference data |
|---|---|---|
| Can identical concept scores hide different predictions? What changes after a reset? | Eqs. (3)–(10), Notes 4 and 8 | [examples.py](../numerics/examples.py) · [examples.json](../reference/examples.json) |
| Does shifting one angle reproduce the derivative? | Note 4, Training and gradients | [gradients.py](../numerics/gradients.py) · [gradients.json](../reference/gradients.json) |
| How can a two-copy sixth response be bounded with integers alone? | Theorem 3, Note 12, Table S2 | [verify_sharp.py](../numerics/verify_sharp.py) · [normalised](../reference/verify_sharp.json) · [six.py](../numerics/six.py) · [full](../reference/six.json) |
| Can twelve inputs each switch one output on three copies? | Theorem 3, Notes 1 and 6 | [switches.py](../numerics/switches.py) · [switches.json](../reference/switches.json) |
| What do state vectors, graph purities and a small Bell decoder give? | Notes 6, 8 and 9 | [states.py](../numerics/states.py) · [states.json](../reference/states.json) |
| What independent computations check the curves and preparation counts? | Figures 3–5 and Notes 8, 9 and 14 | [panels.py](../numerics/panels.py) · [panels.json](../reference/panels.json) |
| What is the cost of testing or locating an edge? | Theorem 5, Eqs. (24)–(26), Notes 10 and 13 | [cover.py](../numerics/cover.py) · [cover.json](../reference/cover.json) |
| Do the costs agree with exact flows? What if only the final decision is sufficient? | Theorems 5–6, Proposition 3, Notes 13–14 | [cover_audit.py](../numerics/cover_audit.py) · [cover_audit.json](../reference/cover_audit.json) |
| What information survives the swap measurement? | Notes 8, 10 and 11 | [observations.py](../numerics/observations.py) · [observations.json](../reference/observations.json) |
| How do independent matrix calculations, tournaments and weighted swaps compare? | Notes 1, 6, 8 and 10–11 | [pair_tests.py](../numerics/pair_tests.py) · [pair_tests.json](../reference/pair_tests.json) |

### 1. Check a gradient

Run `python numerics/gradients.py`. Open `build/results/gradients.json` and find `max_finite_difference_error`. For each gate occurrence the code shifts its angle by $+\pi/2$ and $-\pi/2$ and halves the difference in the measured probabilities. A second calculation uses a small central difference. The reference discrepancy is about $5.7\times10^{-12}$. For a parameter shared by several gates, sum the derivatives over its occurrences. The [four-bit example](classical-pilot.md) shows where this derivative enters the training loss.

### 2. Read a certificate

A certificate contains proposed coefficients for a finite set of inequalities. You can check them without trusting the optimiser that found them. To start with Python's standard library alone run `python numerics/verify_sharp.py`. For the independent enumeration run `python numerics/six.py` with NumPy installed.

The [certificate data](../numerics/cert.json) contain ten representatives. For each one, `C` is the symmetric sign matrix, `l` holds the six row weights, `atoms` and `c` specify the tests with positive weight, and `z` holds the signed coefficients for the 32 exterior sign strings. See Note 12 for the inequalities. Integer arithmetic retains twice each row error.

- The first check fixes the five signs incident to site zero. It covers $2^{10}=1,024$ normalised patterns.
- The second covers $2^{15}=32,768$ labelled patterns. For each row the orbit size is 32 times its normalised size.
- `python reproduce.py quick` compares both outputs with [Table S2](../reference/certificates.csv). The largest ratio is $5,000,000/6,000,000=5/6$. The six-site construction attains this value. Five perfect switches and this optimal sixth response use **different measurements**.
- For twelve sites, `switches.json` records 188 orbit representatives and 385,024 reduced pairs. Exact maximisation over the last sign string covers $4,096^3$ triples. The largest absolute numerator is 360.

The optional [search script](../numerics/sharp.py) writes solver-dependent proposals to `build/results/candidate.json`. It can take longer and may leave incomplete candidates. Verification uses the supplied integer data. The numerical search is excluded from all replay commands.

### 3. Read the graph experiments

Imagine you are choosing between inspecting an individual edge and inspecting a node shared by many candidate edges. The linear programme in Eq. (24) assigns a cost to each choice. On a star the centre can carry evidence of a plant, yet the centre alone cannot identify the affected leaf. The minimax criterion takes the worst edge and averages over a conditioned complex Haar draw on that edge. The guarantee for every pure plant has additional assumptions.

Run `python reproduce.py graphs`. The graph verifier reruns `cover.py`, checks 557 recorded fields, compares the fractional programme with exact flows on 16 graphs at five noise levels, and checks all 1,094 nonempty labelled graphs on two through five vertices at five cost ratios. The latter calculation tests 5,470 graph and cost combinations.

In `cover.json` the original `breakthrough1_` keys cover the graph problem and `breakthrough2_` keys cover final decisions. One example combines a six-leaf star and three disjoint edges with $m=5$ qubits per block and noise $p=0.35$. The optimal cover selects the hub and the three isolated edges. The simulation uses 40 accepted states with ten trials each. It uses seeds 20261217 and 987654321 for states and trials. Success frequencies illustrate this example only. The different graph in Figure 4b uses ten leaves and ten disjoint edges.

In `pair_tests.json` the older group names `lemma1_and_appendixE` and `open_problem_and_weighted_swaps` identify the dilation and twelve-site checks, and graph and swap diagnostics respectively. The repeated linear programmes for graph witnesses give attained values. They cannot certify global maxima.

The tournament field `alt_location_acc_worst_Gstate` retains its historical name. It measures accuracy on **synthetic means**. At $m=5$ and $p=0.10$ the specified planted purity is about 0.1620, below the pure-state lower bound of 0.2150. It cannot represent a worst-case pure plant. See `brackets` in [observations.json](../reference/observations.json) for the comparison and [cover.py](../numerics/cover.py) for trials with sampled conditioned Haar states.

The two bases in `weighted_qubit_swap_proposal.exponent_comparison_m_scaling` refer to $2m$ qubits. To compare with the exponents per block qubit in Figure 4a at the two listed noise rates, take twice the base-two logarithm of each stored base.

For the known-edge example at $m=5$ and $p=4999/5000$, look for `flags.pair_cap` in `cover_audit.json`. It is the integer **15,225,305,345,926,280 pairs**. This is a calculated resource bound. The script does not allocate or prepare that many states.

## Reproducibility

The main comparison files come from the manuscript calculations. We reorganised the scripts for this repository and retained their numerical inputs. The examples file also includes the singlet witness from Note 8. The [plot guide](../plots/README.md) explains the CSV exports. The [optional experiments](../extras/README.md) have a separate set of references.

- The release was tested with CPython 3.11 and the packages pinned in [requirements.txt](../requirements.txt). The runner sets numerical libraries to one thread where supported. The original reference run used Python 3.9.6.
- Integers, fractions stored as strings, Boolean flags and array sizes must agree exactly. Floating values use relative tolerance $2\times10^{-8}$ or absolute tolerance $2\times10^{-10}$. The scripts enforce additional problem-specific checks. In particular the 45 cluster samples must match an independent calculation within $10^{-12}$.
- Elapsed times, library versions and replay file hashes are metadata. They are excluded from numerical comparisons. The supplied certificate coefficients remain fixed.
- The figure check compares all nine CSVs, validates the four PDF and PNG pairs and independently recomputes the cluster grid and 38 rows of copy bounds. Font availability and creation times can affect file bytes.
- To investigate a failure, read `build/logs/`, run the named script directly and compare its output with the linked reference. Check the Python version, pinned packages and assertion settings first. Keep the saved data unchanged. Avoid concurrent runs in the same folder because groups share output files.

A successful replay checks computations for the supplied inputs. The proofs in the paper establish the claims for arbitrary states, graph sizes and measurements.
