# Reading and reproducing the figures

Run this from the repository root in the [project environment](../README.md).

~~~sh
python plots/generate_figures.py
~~~

The script uses NumPy and Matplotlib on a CPU. It writes four PDFs, four PNGs and nine CSVs to `build/figures/`. It computes the curves directly from the paper's formulas or Hamiltonian. It makes no downloads and needs no display. Running it again replaces those outputs. To keep a second run separate, use `python plots/generate_figures.py --output my-run`. Relative paths start from your current directory.

The [reference files](../reference/figures/) let you inspect the plotted values without running Python. CSV names use the **figure numbers in the paper**. The four external graphics retain their original file names because Figure 1 is drawn directly in the TeX source with TikZ.

| Figure | Graphic stem | Source of values |
|---|---|---|
| 1 | Inline TikZ | Diagram of editing a score and resetting a qubit |
| 2 | `fig1_thresholds_switches` | Theorems 1 and 3, Table 1 |
| 3 | `fig2_purity_cluster` | Link counts and a numerical ground state, Supplementary Note 8 |
| 4 | `fig3_noise_and_cover` | Noise exponents and a solved graph cover, Supplementary Notes 8, 10, 11 and 13 |
| 5 | `fig4_hierarchy_separation` | Growth rates and finite bounds on copies, Theorems 5 and 6, Proposition 3 and Supplementary Note 14 |

## Figure 2 · How many inputs can switch one output?

A perfect switch means changing one input between its two reset values forces opposite predictions with certainty. The other inputs are held in a fixed state during that comparison. Different switches may use different states.

- `fig2a_thresholds.csv` gives the smallest ambiguity for at least $r$ switches in the one-copy unitary model. Round $r$ up to the nearest odd integer $L_r$ and use $(L_r-1)/(L_r+1)$ for $n\ge\max(3,r)$. The final row is the special two-qubit case $n=r=2$.
- `fig2b_switches.csv` records the zero-ambiguity maxima over all register sizes. At three copies, `inf` denotes unbounded growth. The hatched bars use the attained value 12 on 12 sites. For two copies, the optimal sixth response $5/6$ comes from a different measurement than the five perfect switches. The plot displays theorem values. The finite certificate checks are separate.

## Figure 3 · Why grouping inputs matters

A state's purity is $\operatorname{tr}(\rho^2)$. After a pure reset of block $u$, the edge purity becomes the purity of the other endpoint $v$. The change, measured as initial minus final, is $\Delta=c_{uv}-c_v$. A positive value certifies entanglement. A nonpositive value is inconclusive.

- `fig3a_chain.csv` lists adjacent blocks and their purities. A cut with $j$ interblock links in this example gives $2^{-j}$. For the middle edge, subtract $1/8$ from $1/4$.
- `fig3b_cluster.csv` comes from diagonalising the real $256\times256$ Hamiltonian of eight qubits on a ring at 45 field strengths. For each normalised ground vector, reshape the vector into a matrix $M$ with $2^k$ rows. The reduced state of the first $k$ qubits is $MM^\mathsf{T}$. Write $P_k$ for its purity. The two plotted contrasts are $P_4-P_2$ and $1-P_4$. Rows with `marker=1` reproduce the five points in Supplementary Note 8.

Try the following after regenerating the figures. Save it as a Python file in the project root or run it in a Python shell there.

~~~python
import csv
with open("build/figures/fig3b_cluster.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["marker"] == "1":
            print(float(row["g"]), round(float(row["delta_m2"]), 5),
                  round(float(row["delta_m4"]), 5))
~~~

At $g=1$ the same state gives $-0.04726$ for two-qubit blocks and $0.53834$ for four-qubit blocks. The grouping changes what the score can certify. Treat an absolute difference below $10^{-12}$ from zero at $g=0$ as floating-point roundoff.

## Figure 4 · Where to measure a noisy graph

Let $p$ be the depolarising rate per qubit, $t=(1-p)^2$ and $h=1+3t$. An exponent $x$ describes leading growth like $2^{mx}$ as block size $m$ increases at fixed noise.

- `fig4a_exponents.csv` has 300 noise samples on one known edge. The sufficient-record rate is $4\log_2(4/h)$ for $h\ge2$ and $2\log_2(8/h)$ otherwise. The individual-swap rate $2\log_2(4/(1+3t^2))$ applies to protocols processing those signs. The remaining curves give lower-bound exponents for sufficient final decisions and single-copy tests.
- `fig4b_cover.csv` has 260 samples for a ten-leaf star and ten disjoint matching edges at $m=5$. In units where measuring an edge costs 1, measuring a node costs $R=(e_m/a_m)^2$. The star costs $\min(R,10)$ and the matching costs $10\min(R,1)$. Their sum gives the optimum. The dotted uniform-edge scale omits its prefactor. The CSV keeps values above the graph's vertical display limit.
- `fig4_markers.csv` gives the three labelled thresholds in panel a and the two finite-size cover transitions in panel b.

## Figure 5 · Which part of the prediction process must be sufficient?

For a sufficient decision, equal scores must give the same final probability. With a sufficient complete record they must also give the same joint distribution of the recorded measurement history.

- `fig5a_matching.csv` contains 200 plotting coordinates for $B$, $\sqrt B$ and $\log_2(2B)$ at fixed block size and noise. These illustrate orders of growth with constants suppressed. The horizontal coordinates can be nonintegral. The shaded region is a gap between bounds.
- `fig5b_bounds.csv` counts **individual preparations** for one known edge at $p=3/4$, $m=5,\ldots,42$. The script uses rational arithmetic for the bounds, rounds the two protocol caps up as prescribed in Note 14, and compares them with the complete-record lower bound before converting to plotting coordinates. The two lower-bound columns contain decimals. Read the cap columns with Python `int` to retain all digits. The joint and separate caps first beat the lower bound at 14 and 33. These crossings compare mathematical bounds on the number of preparations.

The generator follows the version used for the checked manuscript. Numerical libraries may change the last digits of the cluster data. Fonts and PDF creation timestamps can also change the files. Compare the CSV values and the labels when reproducing figures across systems.
