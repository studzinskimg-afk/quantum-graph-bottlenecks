# Earlier experiments and independent checks

These programs are separate from the [main reproduction](../README.md). Run `python reproduce.py extras` from the project root to run all ten. Scripts write fresh results to `build/extras/`. The four-bit pilot prints a table instead. Open [its reference transcript](reference/concept_graph_pilot.txt) or the new file `build/logs/concept_graph_pilot.txt`.

**Suggested starting point.** Work through the [classical comparison](../docs/classical-pilot.md) first. Then vary a parameter in a personal copy of the experiment. Keep the saved [reference data](reference/) for comparison. Numerical results in this folder illustrate specific models and finite examples.

| Script | What to look for |
|---|---|
| [concept_graph_pilot.py](concept_graph_pilot.py) | How revealing one true bit affects the Brier score of the other three |
| [threshold_checks.py](threshold_checks.py) | Fitting Boolean readouts with affine functions, with and without a range constraint |
| [multicopy_thresholds.py](multicopy_thresholds.py) | Repeated input strings versus a physical kernel on all tuples |
| [pillar2_checks.py](pillar2_checks.py) | A two-copy circuit, Hadamard constructions and an exploratory sign search |
| [entanglement_concept_graph.py](entanglement_concept_graph.py) | Bell pairs under noise and a nine-point sweep on a periodic eight-qubit chain |
| [codex_referee.py](codex_referee.py) | Independent checks of switches, state moments, channel examples and Pauli decoding |
| [ref_multicopy.py](ref_multicopy.py) | Dephasing, projectors and symmetric kernels |
| [ref_separation.py](ref_separation.py) | Purity, reset identities, swap statistics and sign recovery |
| [review_access.py](review_access.py) | Permutation traces, rank decoding and a spin chain with a $YY$ interaction |
| [review_switch.py](review_switch.py) | Integer checks of the five-cycle, twelve-site construction, parity and Boolean examples |

### Which noise threshold?

The saved Bell pilot was regenerated for this release. An older output grouped two different comparisons together. The current [results](reference/entanglement_concept_graph.json) separate the Bell-pair witness threshold (about 0.240164), the asymptotic Haar witness threshold (0.219311) and the crossover of the sufficient-record rate with the single-copy lower bound (0.112384). The threshold 0.116434 belongs to the individual-swap comparison. See [the main noise checks](../reference/examples.json).

Use [panels.py](../numerics/panels.py) for the actual 45-point Figure 3b grid. The pilot uses the same periodic Hamiltonian. Eight of its nine field values overlap the figure grid. Its last value, 2.5, exceeds the figure maximum of 2.2. The last example in `review_access.py` has a different interaction. Finite-size examples do not establish thermodynamic phase transitions.
