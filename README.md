# Quantum graph concept bottlenecks

Numerical companion to *Sufficiency limits and interventions in quantum graph concept bottlenecks*.

A classical classifier that only receives a concept vector must give identical predictions for identical vectors. Suppose instead it can measure the physical state from which the concepts were computed. How can we tell if it uses information hidden from those concepts?

Our [two-qubit example](examples/bottleneck.py) gives a test you can run in a few seconds. Two inputs have the same probabilities on both qubits. A gate makes their correlation visible in the output.

| Input | Concept probabilities | Correlation $\langle Z_i X_j\rangle$ | Output probability at $\theta=\pi/2$ |
|---|---|---:|---:|
| $\rho_+$ | $(0.5, 0.5)$ | $+1$ | 0 |
| $\rho_-$ | $(0.5, 0.5)$ | $-1$ | 1 |

**Start with the [guided experiment](docs/first-experiment.md).** It explains the matrices, the intervention and the gradient. If you already work on classical concept correction, try the [four-bit comparison](docs/classical-pilot.md) next. It is an earlier teaching example, separate from the paper's evidence.

## Run locally

Use **CPython 3.11** and a CPU. All inputs are included or generated locally. No GPU, quantum device, training dataset or cloud account is required. After installing the dependencies, runs work offline.

Download and extract the [source ZIP](https://github.com/studzinskimg-afk/quantum-graph-bottlenecks/archive/refs/heads/main.zip) and open a terminal in the folder containing `reproduce.py`. Alternatively, clone with Git.

~~~sh
git clone https://github.com/studzinskimg-afk/quantum-graph-bottlenecks.git
cd quantum-graph-bottlenecks
~~~

On macOS or Linux, create a virtual environment and run the first example.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/bottleneck.py
python reproduce.py quick
~~~

On Windows PowerShell, use the environment's interpreter directly.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples\bottleneck.py
.\.venv\Scripts\python.exe reproduce.py quick
~~~

For all commands below, use that same interpreter. Keep assertions enabled. A successful group ends with `PASS`. A failed comparison exits with a nonzero status and identifies the field or script to inspect.

## Choose a calculation

| Command | What it runs |
|---|---|
| `python reproduce.py` | All manuscript checks, the two-qubit example and all four external figures |
| `python reproduce.py quick` | Gradients, small examples, integer certificates, switches, Bell tests and plot data checks |
| `python reproduce.py graphs` | Graph covers, noisy states, individual swaps, decision bounds and seeded trials |
| `python reproduce.py figures` | An independent data check and regeneration of Figures 2–5 as PDF, PNG and CSV |
| `python reproduce.py extras` | Ten earlier experiments and independent checks, including the classical pilot |

For a first read, [inspect the saved values](reference/) or [open the figure guide](plots/README.md). The [numerical guide](docs/numerical-guide.md) maps paper results to scripts, explains exact versus simulated results and gives expected values. [Earlier experiments](extras/README.md) are kept separate. The optional certificate search is unnecessary for verification.

For five small tests of the tutorial, certificate rejection and numerical comparisons, run `python -m unittest discover -s tests -v`.

## Read the output

- `build/results/` holds new numerical JSON files. [reference/](reference/) holds the saved comparison data.
- `build/figures/` holds regenerated plots and their data. Figure 1 is a diagram drawn directly in the article. The four graphics retain their original file names.
- `build/logs/` holds one transcript per script. Each successful group writes a summary such as `build/all.json` with library versions and elapsed time.
- `build/extras/` holds earlier experiments. The four-bit pilot prints its table to `build/logs/concept_graph_pilot.txt` when run through the group.

Re-running replaces generated outputs for the selected group. Keep personal edits outside `build/`. The [verification notes](docs/numerical-guide.md#reproducibility) explain tolerances and how to diagnose a mismatch.

![Two panels comparing growth of copy costs on matchings and one known edge](reference/figures/fig4_hierarchy_separation.png)

*Figure 5 in the manuscript.* The shaded gap on a matching is between known bounds. On one known edge the joint and separate protocol caps first fall below the complete-record lower bound at block sizes 14 and 33. These curves count state preparations. They do not measure running time.

## Referencing this work

Use the manuscript title above and the [repository URL](https://github.com/studzinskimg-afk/quantum-graph-bottlenecks). To identify the exact code used in an experiment, also record the commit from `git rev-parse HEAD` and the version information in your run summary.
