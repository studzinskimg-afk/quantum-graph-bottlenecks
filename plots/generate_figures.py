#!/usr/bin/env python3
"""Regenerate manuscript Figures 2 to 5 and their underlying data.

Figure 1 is drawn directly in LaTeX. The four graphics retain their original
external file names so the regenerated PDFs can be used without editing TeX.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "build" / "figures"

INK = "#15334B"
TEAL = "#00796B"
CORAL = "#D95F02"
BLUE = "#2B6CB0"
PURPLE = "#6B46C1"
SLATE = "#5A6B7C"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
}


def write_csv(output: Path, filename: str, header, rows) -> None:
    with (output / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def save_fig(output: Path, fig: plt.Figure, name: str) -> None:
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"Saved {name}.pdf and {name}.png")


# ---------------------------------------------------------------------------
# Manuscript Figure 2: Single-copy ambiguity staircase & multi-copy switch transitions
# ---------------------------------------------------------------------------
def plot_switches(output: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    r_vals = np.arange(1, 10)
    L_r = np.array([r if r % 2 == 1 else r + 1 for r in r_vals])
    T_vals = (L_r - 1.0) / (L_r + 1.0)

    # The diamond uses a different dimension constraint from the staircase.
    write_csv(
        output,
        "fig2a_thresholds.csv",
        ("scope", "r", "minimum_ambiguity"),
        [("n>=max(3,r)", r, value) for r, value in zip(r_vals, T_vals)] + [("n=2", 2, 1)],
    )

    ax1.step(
        r_vals,
        T_vals,
        where="mid",
        color=INK,
        lw=2.0,
        zorder=4,
        label=r"$T_{n,r}=(L_r-1)/(L_r+1)$ ($n\geq\max\{3,r\}$)",
    )
    ax1.fill_between(r_vals, 0, T_vals, step="mid", color=INK, alpha=0.08, zorder=1)
    ax1.scatter(r_vals, T_vals, color=TEAL, edgecolor="white", s=42, lw=0.9, zorder=5)

    ax1.scatter(
        [2],
        [1.0],
        color=CORAL,
        marker="D",
        s=44,
        zorder=6,
        label=r"Reversible $n=r=2$ ($T_{2,2}=1$)",
    )
    ax1.annotate(
        r"$T_{2,2}=1$ (parity)",
        xy=(2.08, 1.0),
        xytext=(3.0, 0.96),
        fontsize=7.3,
        color=CORAL,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85, shrinkA=1, shrinkB=3),
    )

    ax1.annotate(
        "Signed majority\n$D=1/2, R_{(2)}>1/2$",
        xy=(2.5, 0.49),
        xytext=(3.4, 0.21),
        fontsize=7.2,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.8, connectionstyle="arc3,rad=-0.15"),
    )
    ax1.text(
        6.8,
        0.50,
        "Below the threshold\n$D < T_{n,r} \\Rightarrow R_{(r)} \\leq D$",
        fontsize=7.0,
        color=SLATE,
        ha="center",
        va="center",
        style="italic",
    )

    ax1.set_xlim(0.5, 9.5)
    ax1.set_ylim(-0.04, 1.09)
    ax1.set_xticks(r_vals)
    ax1.set_yticks([0.0, 0.25, 0.5, 2.0 / 3.0, 0.75, 0.8, 1.0])
    ax1.set_yticklabels(["0", "1/4", "1/2", "2/3", "3/4", "4/5", "1"])
    ax1.set_xlabel(r"Number of perfect switches $r$")
    ax1.set_ylabel(r"Minimum ambiguity $T_{n,r}$")
    ax1.set_title("a   Single-copy intervention threshold", loc="left", pad=8)
    ax1.grid(axis="y", ls=":", lw=0.5, color="#CBD5E0", zorder=0)
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E0",
        fontsize=6.7,
    )

    # Panel (b)
    copies = np.array([1, 2, 3])
    width = 0.24
    bool_counts = [1, 4, 10]
    unit_counts = [1, 4, 12]
    cptp_counts = [1, 5, 12]

    # In the hatched bars, 12 is an attained count at n = 12.
    # The supremum over all register sizes is infinite.
    write_csv(
        output,
        "fig2b_switches.csv",
        (
            "copies",
            "deterministic_sup",
            "projective_sup",
            "general_sup",
            "projective_bar_height",
            "general_bar_height",
        ),
        (
            (k, b, u if k < 3 else "inf", c if k < 3 else "inf", u, c)
            for k, b, u, c in zip(copies, bool_counts, unit_counts, cptp_counts)
        ),
    )

    b1 = ax2.bar(
        copies - width,
        bool_counts,
        width,
        color=SLATE,
        label="Boolean on repeated strings",
        zorder=3,
    )
    b2 = ax2.bar(
        copies, unit_counts, width, color=TEAL, label="Unitary + projective readout", zorder=3
    )
    b3 = ax2.bar(
        copies + width, cptp_counts, width, color=CORAL, label="General binary POVM", zorder=3
    )

    b2[2].set_hatch("///")
    b2[2].set_edgecolor("white")
    b3[2].set_hatch("///")
    b3[2].set_edgecolor("white")

    for bar, val in zip(b1, ["1", "4", "10"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            val,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=SLATE,
        )
    for idx, (bar, val) in enumerate(zip(b2, ["1", "4", r"$\infty$"])):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            val,
            ha="center",
            va="bottom",
            fontsize=8.8 if idx == 2 else 7.5,
            fontweight="bold",
            color=TEAL,
        )
    for idx, (bar, val) in enumerate(zip(b3, ["1", "5", r"$\infty$"])):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            val,
            ha="center",
            va="bottom",
            fontsize=8.8 if idx == 2 else 7.5,
            fontweight="bold",
            color=CORAL,
        )

    ax2.annotate(
        r"Sixth response $5/6$",
        xy=(2 + width, 5.25),
        xytext=(1.22, 7.8),
        fontsize=7.2,
        color=CORAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85),
    )
    ax2.text(
        3.12,
        6.2,
        r"$>n/4$" + "\n(12 on 12)",
        ha="center",
        va="center",
        fontsize=6.8,
        color="white",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=INK, edgecolor="none", alpha=0.88),
    )

    ax2.set_xticks(copies)
    ax2.set_xticklabels(["1 copy", "2 copies", "3 copies"])
    ax2.set_ylim(0, 14.5)
    ax2.set_ylabel(r"Max perfect switches at $D^{(k)}=0$")
    ax2.set_title("b   Multi-copy zero-ambiguity ceilings", loc="left", pad=8)
    ax2.grid(axis="y", ls=":", lw=0.5, color="#CBD5E0", zorder=0)
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E0",
        fontsize=6.7,
    )

    save_fig(output, fig, "fig1_thresholds_switches")


# ---------------------------------------------------------------------------
# Manuscript Figure 3: Cluster-chain purities & 8-qubit transverse-field cluster ground state
# ---------------------------------------------------------------------------
def exact_cluster_ground_differences():
    """Diagonalise the full 256-dimensional Hamiltonian in floating point."""
    N = 8
    dim = 1 << N
    I2 = np.eye(2, dtype=float)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)

    def kron_ops(ops):
        res = ops[0]
        for op in ops[1:]:
            res = np.kron(res, op)
        return res

    H_clust = np.zeros((dim, dim), dtype=float)
    H_field = np.zeros((dim, dim), dtype=float)
    for i in range(N):
        ops_c = [I2] * N
        ops_c[(i - 1) % N] = Z2
        ops_c[i] = X2
        ops_c[(i + 1) % N] = Z2
        H_clust -= kron_ops(ops_c)
        ops_f = [I2] * N
        ops_f[i] = X2
        H_field -= kron_ops(ops_f)

    def purity_of_prefix(psi: np.ndarray, k: int) -> float:
        mat = psi.reshape(1 << k, 1 << (N - k))
        rho = mat @ mat.T
        return float(np.sum(rho * rho))

    g_dense = np.linspace(0.0, 2.2, 45)
    g_pts = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

    def eval_grid(gs):
        d2, d4 = [], []
        for g in gs:
            _, evecs = np.linalg.eigh(H_clust + g * H_field)
            psi = evecs[:, 0]
            c2 = purity_of_prefix(psi, 2)
            c4 = purity_of_prefix(psi, 4)
            d2.append(c4 - c2)
            d4.append(1.0 - c4)
        return np.array(d2), np.array(d4)

    d2_dense, d4_dense = eval_grid(g_dense)
    d2_pts, d4_pts = eval_grid(g_pts)
    return g_dense, d2_dense, d4_dense, g_pts, d2_pts, d4_pts


def plot_cluster(output: Path) -> None:
    g_dense, d2_dense, d4_dense, g_pts, d2_pts, d4_pts = exact_cluster_ground_differences()

    # The five marker fields coincide with every tenth grid point.
    np.testing.assert_allclose(g_dense[::10], g_pts, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d2_dense[::10], d2_pts, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d4_dense[::10], d4_pts, rtol=0, atol=1e-12)
    write_csv(
        output,
        "fig3b_cluster.csv",
        ("g", "delta_m2", "delta_m4", "marker"),
        (
            (g, d2, d4, int(i % 10 == 0))
            for i, (g, d2, d4) in enumerate(zip(g_dense, d2_dense, d4_dense))
        ),
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.subplots_adjust(wspace=0.26)

    # Panel (a): True-aspect 4-block cluster chain
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.85, 8.65)
    ax1.set_ylim(-2.55, 2.65)
    ax1.axis("off")

    xs = [0.0, 2.6, 5.2, 7.8]
    node_p = ["1/2", "1/8", "1/8", "1/2"]
    write_csv(
        output,
        "fig3a_chain.csv",
        ("u", "v", "c_u", "c_v", "c_uv"),
        (
            (i + 1, i + 2, float(Fraction(left)), float(Fraction(right)), 0.25)
            for i, (left, right) in enumerate(zip(node_p, node_p[1:]))
        ),
    )
    for idx, x in enumerate(xs):
        rect = FancyBboxPatch(
            (x - 0.58, -1.05),
            1.16,
            2.10,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor="#F0F4F8",
            edgecolor="#9FB3C8",
            lw=0.9,
            zorder=1,
        )
        ax1.add_patch(rect)
        ax1.plot([x, x], [-0.66, 0.66], color=INK, lw=1.35, zorder=2)
        ax1.text(
            x,
            1.48,
            f"$v_{idx + 1}$",
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=INK,
        )
        ax1.text(
            x, -1.55, f"$c_v={node_p[idx]}$", ha="center", va="center", fontsize=7.5, color=INK
        )

    links = [(0.0, 2.6, 0.0), (2.6, 5.2, 0.66), (2.6, 5.2, -0.66), (5.2, 7.8, 0.0)]
    for x0, x1, y in links:
        ax1.plot([x0, x1], [y, y], color=TEAL, lw=1.85, zorder=2)

    for x in xs:
        for y in (-0.66, 0.0, 0.66):
            ax1.add_patch(Circle((x, y), 0.16, facecolor="white", edgecolor=INK, lw=1.15, zorder=4))

    for xm in (1.3, 3.9, 6.5):
        ax1.text(
            xm,
            -2.18,
            r"$c_{uv}=1/4$",
            ha="center",
            va="center",
            fontsize=7.4,
            color=TEAL,
            fontweight="bold",
        )
    ax1.text(
        3.9,
        2.24,
        r"$\Delta_{v_2\to v_2 v_3}=\Delta_{v_3\to v_2 v_3}=1/8$",
        ha="center",
        va="center",
        fontsize=7.2,
        color=CORAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5EB", edgecolor=CORAL, lw=0.65),
    )
    chain_title = ax1.set_title("a   Four-block cluster chain & reset witness", loc="left", pad=8)
    # Wider fallback fonts would otherwise cross the second panel's y-axis.
    if chain_title.get_fontproperties().get_name() != "Helvetica":
        chain_title.set_fontsize(7.7)

    # Panel (b)
    ax2.axhline(0.0, color=SLATE, lw=0.8, ls="--", zorder=1)
    ax2.plot(g_dense, d4_dense, color=TEAL, lw=2.0, label=r"$m=4$ qubits/block", zorder=3)
    ax2.scatter(g_pts, d4_pts, color=TEAL, edgecolor="white", s=34, lw=0.8, zorder=4)
    ax2.plot(g_dense, d2_dense, color=CORAL, lw=2.0, label=r"$m=2$ qubits/block", zorder=3)
    ax2.scatter(g_pts, d2_pts, color=CORAL, edgecolor="white", s=34, lw=0.8, zorder=4)

    ax2.fill_between(g_dense, 0, np.maximum(d4_dense, 0), color=TEAL, alpha=0.09, zorder=0)
    ax2.text(
        0.56, 0.34, "Entanglement\ncertified ($\\Delta > 0$)", fontsize=7.2, color=TEAL, ha="center"
    )
    ax2.text(
        1.26,
        -0.14,
        "Witness nonpositive ($\\Delta \\leq 0$)",
        fontsize=7.1,
        color=CORAL,
        ha="center",
    )

    ax2.set_xlim(-0.05, 2.2)
    ax2.set_ylim(-0.20, 0.85)
    ax2.set_xlabel(r"Transverse field strength $g$")
    ax2.set_ylabel(r"Reset purity contrast $\Delta_{u\to uv}=c_{uv}-c_v$")
    ax2.set_title("b   Block-size sensitivity in 8-qubit ground state", loc="left", pad=8)
    ax2.grid(axis="both", ls=":", lw=0.5, color="#CBD5E0", zorder=0)
    ax2.legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E0"
    )

    save_fig(output, fig, "fig2_purity_cluster")


# ---------------------------------------------------------------------------
# Manuscript Figure 4: Noise-exponent landscape & fractional vertex-edge cover phases
# ---------------------------------------------------------------------------
def plot_noise(output: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.05, 1.12]}
    )
    fig.subplots_adjust(wspace=0.30)

    p_grid = np.linspace(0.0, 0.65, 300)
    t = (1.0 - p_grid) ** 2
    h = 1.0 + 3.0 * t

    exp_record = np.where(h >= 2.0, 4.0 * np.log2(4.0 / h), 2.0 * np.log2(8.0 / h))
    exp_weighted = 2.0 * np.log2(4.0 / (1.0 + 3.0 * t**2))
    exp_final_lb = 0.5 * exp_record
    exp_single = np.ones_like(p_grid)

    write_csv(
        output,
        "fig4a_exponents.csv",
        ("p", "record_rate", "qubit_swap_rate", "decision_lower", "single_copy_lower"),
        zip(p_grid, exp_record, exp_weighted, exp_final_lb, exp_single),
    )

    ax1.plot(
        p_grid, exp_record, color=INK, lw=2.1, label=r"Complete-record sufficient ($\eta_*^{-2}$)"
    )
    ax1.plot(
        p_grid,
        exp_weighted,
        color=TEAL,
        lw=1.9,
        ls="-.",
        label=r"Individual qubit swaps ($W_{\mathrm{q}}^{-1}$)",
    )
    ax1.plot(
        p_grid,
        exp_final_lb,
        color=CORAL,
        lw=1.9,
        ls="--",
        label=r"Answer-only coherent LB ($\eta_*^{-1}$)",
    )
    ax1.plot(p_grid, exp_single, color=SLATE, lw=1.4, ls=":", label=r"Single-copy LB ($2^m$)")

    p_c = 1.0 - math.sqrt((2.0**1.75 - 1.0) / 3.0)
    p_w = 1.0 - math.sqrt((2.0 * math.sqrt(2.0) - 1.0) / 3.0)
    p_h2 = 1.0 - 1.0 / math.sqrt(3.0)
    for xv, lbl, col in [
        (p_c, r"$p_{\mathrm{c}}$", SLATE),
        (p_w, r"$p_{\mathrm{w}}$", SLATE),
        (p_h2, r"$h=2$", PURPLE),
    ]:
        ax1.axvline(xv, color=col, lw=0.85, ls=":", alpha=0.85, zorder=1)
        ax1.text(
            xv,
            5.62,
            lbl,
            fontsize=7.3,
            color=col,
            fontweight="bold",
            ha="center",
            va="bottom",
            clip_on=False,
        )

    ax1.set_xlim(0.0, 0.65)
    ax1.set_ylim(0.0, 5.55)
    ax1.set_xlabel(r"Local depolarizing rate $p$")
    ax1.set_ylabel(r"Asymptotic exponent per block qubit")
    ax1.set_title("a   Known-edge noise scaling exponents", loc="left", pad=16)
    ax1.grid(axis="y", ls=":", lw=0.5, color="#CBD5E0")
    ax1.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E0",
        fontsize=6.6,
    )

    # Panel (b)
    m = 5
    L = 2**m
    d = L**2
    r_star, s_match = 10, 10
    B = r_star + s_match
    Delta = r_star

    p2 = np.linspace(0.0, 0.60, 260)
    t2 = (1.0 - p2) ** 2
    h2 = 1.0 + 3.0 * t2
    a_m = (h2**m - 1.0) / (L * (d + 1.0))
    e_m = (h2 ** (2 * m) - 1.0) / (d * (d + 1.0))
    R = (e_m / a_m) ** 2

    lam_edge_units = np.minimum(R, r_star) + s_match * np.minimum(R, 1.0)
    pure_edge = np.full_like(p2, float(B))
    pure_node = (1.0 + s_match) * R
    old_unif_lb = B / (1.0 + Delta / R)

    h_hyb_lo = (L * math.sqrt(r_star) - 1.0) ** (1.0 / m)
    p_hyb_lo = 1.0 - math.sqrt((h_hyb_lo - 1.0) / 3.0)
    h_hyb_hi = (L - 1.0) ** (1.0 / m)
    p_hyb_hi = 1.0 - math.sqrt((h_hyb_hi - 1.0) / 3.0)

    write_csv(
        output,
        "fig4b_cover.csv",
        ("p", "R", "all_edges", "all_nodes", "uniform_scale", "optimal_cover"),
        zip(p2, R, pure_edge, pure_node, old_unif_lb, lam_edge_units),
    )
    write_csv(
        output,
        "fig4_markers.csv",
        ("panel", "marker", "p"),
        [
            ("a", "p_c", p_c),
            ("a", "p_w", p_w),
            ("a", "h=2", p_h2),
            ("b", "R=10", p_hyb_lo),
            ("b", "R=1", p_hyb_hi),
        ],
    )

    ax2.axvspan(0.0, p_hyb_lo, color=TEAL, alpha=0.06, zorder=0)
    ax2.axvspan(p_hyb_lo, p_hyb_hi, color=CORAL, alpha=0.10, zorder=0)
    ax2.axvspan(p_hyb_hi, 0.60, color=BLUE, alpha=0.07, zorder=0)

    ax2.plot(p2, pure_edge, color=TEAL, lw=1.5, ls="--", label=r"Pure edge cover ($B=20$)")
    ax2.plot(p2, pure_node, color=BLUE, lw=1.5, ls="-.", label=r"Pure vertex cover ($11 R$)")
    ax2.plot(
        p2, old_unif_lb, color=SLATE, lw=1.5, ls=":", label=r"Uniform scale $B/(1+\Delta_G/R)$"
    )
    ax2.plot(p2, lam_edge_units, color=INK, lw=2.3, label=r"Optimal LP cover $e_m^2\lambda$")

    # Label the three regions above the axes.
    ax2.text(
        p_hyb_lo / 2,
        25.4,
        "Edge cover",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=TEAL,
        fontweight="bold",
        clip_on=False,
    )
    ax2.text(
        (p_hyb_lo + p_hyb_hi) / 2,
        25.4,
        "Hybrid",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=CORAL,
        fontweight="bold",
        clip_on=False,
    )
    ax2.text(
        (p_hyb_hi + 0.60) / 2,
        25.4,
        "Node cover",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=BLUE,
        fontweight="bold",
        clip_on=False,
    )

    ax2.set_xlim(0.0, 0.60)
    ax2.set_ylim(0.0, 25.0)
    ax2.set_xlabel(r"Local depolarizing rate $p$ ($m=5$)")
    ax2.set_ylabel(r"Normalized cost $e_m^2 \times \mathrm{cost}$")
    ax2.set_title(r"b   Fractional cover phases on $K_{1,10}\sqcup M_{10}$", loc="left", pad=16)
    ax2.grid(axis="y", ls=":", lw=0.5, color="#CBD5E0")
    ax2.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E0",
        fontsize=6.6,
    )

    save_fig(output, fig, "fig3_noise_and_cover")


# ---------------------------------------------------------------------------
# Manuscript Figure 5: Graph scaling and the separation between a decision and a complete record
# ---------------------------------------------------------------------------
def plot_copy_cost(output: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.subplots_adjust(wspace=0.31)

    # Panel (a) illustrates asymptotic bounds, with constants suppressed.
    B_vals = np.logspace(2, 6, 200)
    y_par = np.log2(2.0 * B_vals)
    y_fin = np.sqrt(B_vals)
    y_rec = B_vals

    write_csv(
        output,
        "fig5a_matching.csv",
        ("B_plot_coordinate", "record_order", "decision_lower_order", "parallel_upper_order"),
        zip(B_vals, y_rec, y_fin, y_par),
    )

    ax1.loglog(B_vals, y_rec, color=INK, lw=2.2, label=r"Complete-record sufficient: $\Theta(B)$")
    ax1.loglog(
        B_vals,
        y_fin,
        color=CORAL,
        lw=2.1,
        ls="--",
        label=r"Answer-only coherent LB: $\Omega(\sqrt{B})$",
    )
    ax1.loglog(
        B_vals,
        y_par,
        color=TEAL,
        lw=2.0,
        ls="-.",
        label=r"Unrestricted parallel swaps: $O(\log 2B)$",
    )

    ax1.fill_between(B_vals, y_fin, y_rec, color=CORAL, alpha=0.07)
    ax1.text(
        1.5e5, 8e3, "Open gap\n(coherent\nanswer-only)", fontsize=6.8, color=CORAL, ha="center"
    )
    ax1.annotate(
        "",
        xy=(5e4, np.sqrt(5e4) * 0.88),
        xytext=(5e4, np.log2(1e5) * 1.15),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.0),
    )
    ax1.text(
        3.8e4,
        48.0,
        "Poly vs.\nlog",
        fontsize=6.9,
        color=TEAL,
        fontweight="bold",
        ha="right",
        va="center",
    )

    ax1.set_xlim(1e2, 1e6)
    ax1.set_ylim(5, 2e6)
    ax1.set_xlabel(r"Number of disjoint edges $B$ in matching $M_B$")
    ax1.set_ylabel(r"Asymptotic copy scaling (fixed $m,p$)")
    ax1.set_title("a   Graph-size separation on a matching", loc="left", pad=8)
    ax1.grid(which="major", ls=":", lw=0.5, color="#CBD5E0")
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E0",
        fontsize=6.6,
    )

    # Panel (b) uses exact arithmetic before converting to plotting coordinates.
    p = Fraction(3, 4)
    h = 1 + 3 * (1 - p) ** 2
    m_vals = np.arange(5, 43)
    rows = []
    for m in map(int, m_vals):
        L = 2**m
        d = L**2
        beta_upper = Fraction(8 * L, d + 1)
        power = h**m
        a_m = (power - 1) / (L * (d + 1))
        e_m = (power**2 - 1) / (d * (d + 1))
        Gamma = (power - 1) ** 2 / (d * (d + 1))
        A, H = Fraction(L - 1, L), Fraction(d - 1, d)
        record = Fraction(28, 10**6) / (a_m**2 + e_m**2)
        R0 = (L + 1) ** 2 * A
        separate = 22 * math.ceil(24 * R0 / a_m)
        joint = (2 + 20 * (L + 1)) * math.ceil(24 / a_m)
        positivity = (1 - beta_upper) / (6 * (2 * a_m / A + Gamma / H))
        rows.append(
            (
                m,
                float(record),
                separate,
                joint,
                float(positivity),
                int(separate < record),
                int(joint < record),
            )
        )

    write_csv(
        output,
        "fig5b_bounds.csv",
        (
            "m",
            "record_lower",
            "separate_cap",
            "joint_cap",
            "positivity_lower",
            "separate_below_record",
            "joint_below_record",
        ),
        rows,
    )
    # Check crossings with exact integers and fractions, never rounded floats.
    idx_cross = next(i for i, row in enumerate(rows) if row[5])
    m_cross = rows[idx_cross][0]
    m_joint = next(row[0] for row in rows if row[6])
    if (m_cross, m_joint) != (33, 14):
        raise ValueError(f"Unexpected crossover sizes {m_cross}, {m_joint}")
    rec_lb, sep_ub, coh_ub, pos_lb = np.asarray([row[1:5] for row in rows], dtype=float).T
    y_cross = sep_ub[idx_cross]

    ax2.semilogy(
        m_vals,
        rec_lb,
        color=INK,
        lw=2.1,
        label=r"Complete-record LB: $2.8\cdot 10^{-5}/(a_m^2+e_m^2)$",
    )
    ax2.semilogy(
        m_vals, sep_ub, color=TEAL, lw=2.0, ls="-.", label=r"Answer-only fresh pairs: $O(L^2/a_m)$"
    )
    ax2.semilogy(
        m_vals, coh_ub, color=BLUE, lw=1.9, ls="--", label=r"Answer-only joint: $O(L/a_m)$"
    )
    ax2.semilogy(
        m_vals,
        pos_lb,
        color=CORAL,
        lw=1.8,
        ls=":",
        label=r"Answer-only positivity LB: $\Omega(a_m^{-1})$",
    )

    ax2.scatter([m_cross], [y_cross], color=TEAL, edgecolor="white", s=40, lw=0.9, zorder=6)
    ax2.annotate(
        f"Fresh-pair crossover\n($m={m_cross}$)",
        xy=(m_cross, y_cross),
        xytext=(8.5, 1e54),
        fontsize=6.9,
        color=TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9, connectionstyle="arc3,rad=-0.16"),
    )

    ax2.set_xlim(5, 42)
    ax2.set_xticks([5, 10, 15, 20, 25, 30, 35, 42])
    ax2.set_ylim(1e2, 1e72)
    ax2.set_xlabel(r"Block size $m$ qubits (known edge $K_2$, $p=0.75$)")
    ax2.set_ylabel(r"Copies $T$ (log scale)")
    ax2.set_title("b   Exponential saving of answer-only sufficiency", loc="left", pad=8)
    ax2.grid(which="major", ls=":", lw=0.5, color="#CBD5E0")
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E0",
        fontsize=6.1,
    )

    save_fig(output, fig, "fig4_hierarchy_separation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for PDFs, PNGs and CSVs (default build/figures in the project)",
    )
    output = parser.parse_args().output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        plot_switches(output)
        plot_cluster(output)
        plot_noise(output)
        plot_copy_cost(output)
    print(f"Saved four figures and nine CSVs in {output}")


if __name__ == "__main__":
    main()
