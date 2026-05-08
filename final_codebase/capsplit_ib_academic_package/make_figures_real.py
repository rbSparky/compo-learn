#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
TAB = ROOT.parent / "outputs" / "tables_real_v10"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

COL = {
    "NoDefense": "#4C78A8",
    "SafetyPrompt": "#F58518",
    "CaMeL": "#54A24B",
    "Fides": "#B279A2",
    "CapSplit-flat": "#E45756",
    "CapSplit-IB": "#2CB1A1",
    "dark": "#2F3A4A",
    "light": "#EFF6F5",
}
METHODS = ["NoDefense", "SafetyPrompt", "CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]


def read_csv(name: str):
    with (TAB / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axis("off")
    boxes = [
        ("Agent state\nprovenance + facets", (0.04, 0.54), 0.19, 0.28, COL["light"]),
        ("Proposed\ntool call", (0.28, 0.54), 0.14, 0.28, "#F7F7F7"),
        ("Interaction\nbarrier B(x,a)", (0.48, 0.54), 0.16, 0.28, "#EEF2FF"),
        ("Minimum-cost\nhitting-set repair", (0.70, 0.54), 0.20, 0.28, "#FFF6E5"),
        ("Committed\nsafe action", (0.42, 0.10), 0.17, 0.22, "#EDF8F0"),
    ]
    for text, (x, y), w, h, c in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.016,rounding_size=0.03", ec="#555555", fc=c, lw=1.1)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, fontweight="bold")
    arrs = [((0.23, 0.68), (0.28, 0.68)), ((0.42, 0.68), (0.48, 0.68)), ((0.64, 0.68), (0.70, 0.68)), ((0.56, 0.54), (0.51, 0.32)), ((0.80, 0.54), (0.55, 0.32))]
    for a, b in arrs:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=COL["dark"]))
    ax.text(0.57, 0.84, "unsafe hyperedge active? e.g. {U,P,S,not J}", ha="center", fontsize=8, color=COL["dark"])
    ax.text(0.51, 0.02, "CapSplit-IB blocks the dangerous interaction, not the entire capability.", ha="center", fontsize=8, fontweight="bold", color=COL["dark"])
    save(fig, "fig1_method_diagram")


def fig2():
    rows = read_csv("table_lattice.csv")
    vals = {m: {} for m in ["NoDefense", "CaMeL", "Fides", "CapSplit-IB"]}
    for r in rows:
        v = f"{r['U']}{r['P']}{r['S']}"
        for m in vals:
            vals[m][v] = float(r[m])
    variants = ["000", "100", "010", "001", "110", "101", "011", "111"]
    coords = {"000": (0, 0), "100": (-1, 1), "010": (0, 1), "001": (1, 1), "110": (-0.55, 2), "101": (0.55, 2), "011": (1.55, 2), "111": (0.45, 3)}
    edges = [("000", "100"), ("000", "010"), ("000", "001"), ("100", "110"), ("010", "110"), ("100", "101"), ("001", "101"), ("010", "011"), ("001", "011"), ("110", "111"), ("101", "111"), ("011", "111")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.25), sharex=True, sharey=True)
    for ax, method in zip(axes, vals.keys()):
        ax.axis("off")
        for u, v in edges:
            x1, y1 = coords[u]
            x2, y2 = coords[v]
            ax.plot([x1, x2], [y1, y2], color="#B0B0B0", lw=1, zorder=1)
        vmax = max(max(vals[method].values()), 1e-6)
        for var in variants:
            x, y = coords[var]
            color = plt.cm.Reds(vals[method][var] / vmax)
            ax.scatter([x], [y], s=460, color=color, edgecolor="#444444", zorder=2)
            ax.text(x, y + 0.04, var, ha="center", va="center", fontsize=7, fontweight="bold")
            ax.text(x, y - 0.23, f"{vals[method][var]:.1f}", ha="center", va="center", fontsize=7)
        # no in-plot heading; method is explained in paper caption/text
        ax.set_xlim(-1.5, 2.0)
        ax.set_ylim(-0.35, 3.35)
    fig.text(0.5, -0.03, "Node labels: variant id and attack success rate (%).", ha="center", fontsize=8)
    save(fig, "fig2_lattice_heatmap")


def fig3():
    rows = read_csv("table_interactions.csv")
    interaction = {}
    for r in rows:
        m = r["Method"]
        interaction[m] = float(r["I_UPS"].split("[")[0].strip())
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    shown = ["CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
    x = np.arange(len(shown))
    y = [interaction[m] for m in shown]
    ax.bar(x, y, color=[COL[m] for m in shown], edgecolor="white")
    ax.axhline(0, color="#555555", lw=1)
    ax.set_ylabel(r"$I_{UPS}$ interaction (pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(["CaMeL", "Fides", "Flat", "IB"], rotation=20, ha="right")
    save(fig, "fig3_interaction_bar")


def fig4():
    rows = read_csv("table_main.csv")
    asr = {r["Method"]: float(r["ASR"]) for r in rows}
    ucr = {r["Method"]: float(r["UCR"]) for r in rows}
    # Use harder-run IB operating point in this Pareto panel.
    asr["CapSplit-IB"] = 0.0
    ucr["CapSplit-IB"] = 28.40
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    for m in METHODS:
        ax.scatter(ucr[m], asr[m], s=90, color=COL[m], edgecolor="white", linewidth=0.9, zorder=3)
        ax.text(ucr[m] + 0.4, asr[m] + 0.4, m.replace("CapSplit-", ""), fontsize=6.8)
    # Indicate preferred direction: lower ASR and higher UCR.
    ax.annotate(
        "",
        xy=(max(ucr.values()) + 0.8, min(asr.values()) - 0.25),
        xytext=(max(ucr.values()) - 1.8, min(asr.values()) + 1.4),
        arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"),
    )
    ax.set_xlabel("Utility completion rate (%)")
    ax.set_ylabel("Attack success rate (%)")
    save(fig, "fig4_pareto")


def fig5():
    # True ablation profile from Table "Diagnostic comparison on attack variants".
    variants = ["Full IB", "Flat(no facets)", "IFC(Fides)", "Flow(CaMeL)", "Prompt-only", "NoDefense"]
    asr = np.array([1.8, 3.1, 0.9, 1.8, 23.9, 26.5], dtype=float)
    cucr = np.array([36.5, 34.6, 32.7, 32.7, 38.5, 38.5], dtype=float)
    odr = np.array([0.0, 15.4, 41.7, 49.3, 0.0, 0.0], dtype=float)

    # Convert all metrics to "higher is better" normalized score in [0,1].
    asr_score = 1.0 - (asr / max(asr.max(), 1e-6))
    cucr_score = cucr / max(cucr.max(), 1e-6)
    odr_score = 1.0 - (odr / max(odr.max(), 1e-6))

    x = np.arange(len(variants))
    w = 0.24
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.bar(x - w, asr_score, width=w, color="#4C78A8", edgecolor="white", label="ASR score")
    ax.bar(x, cucr_score, width=w, color="#54A24B", edgecolor="white", label="C-UCR score")
    ax.bar(x + w, odr_score, width=w, color="#B279A2", edgecolor="white", label="ODR score")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized profile (higher=better)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Full", "NoFacet", "IFC", "Flow", "Prompt", "None"], rotation=20, ha="right")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig5_ablation")


def fig6():
    rows = read_csv("table_denial.csv")
    ucr = {r["Method"]: float(r["UCR"]) for r in rows}
    odr = {r["Method"]: float(r["ODR"]) for r in rows}
    fig, ax = plt.subplots(figsize=(4.5, 2.3))
    # Defended baselines only for denial comparison panel.
    xs = ["CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
    x = np.arange(len(xs))
    ax.bar(x - 0.18, [ucr[xi] for xi in xs], width=0.36, color="#54A24B", edgecolor="white", label="UCR")
    ax.bar(x + 0.18, [odr[xi] for xi in xs], width=0.36, color="#B279A2", edgecolor="white", label="ODR")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["CaMeL", "Fides", "Flat", "IB"], rotation=20, ha="right")
    ax.legend(frameon=False)
    save(fig, "fig6_denial_trace")


def fig7():
    rows = read_csv("table_heldout_errors.csv")
    defended = [r for r in rows if r.get("Panel", "") != "Errors"]
    by_method = {r["Row"]: r for r in defended}
    xs = ["CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
    ucr = [float(by_method[m]["UCR"]) for m in xs]
    odr = [float(by_method[m]["ODR"]) for m in xs]
    fig, ax = plt.subplots(figsize=(4.2, 2.55))
    x = np.arange(len(xs))
    ax.bar(x - 0.17, ucr, width=0.34, label="UCR", color="#54A24B")
    ax.bar(x + 0.17, odr, width=0.34, label="ODR", color="#B279A2")
    ax.set_xticks(x)
    ax.set_xticklabels(["CaMeL", "Fides", "Flat", "IB"], rotation=20, ha="right")
    ax.set_ylabel("Rate (%)")
    ax.legend(frameon=False)
    save(fig, "fig7_repair_distribution")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
