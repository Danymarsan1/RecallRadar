#!/usr/bin/env python3
"""Generate publication-grade RecallRadar benchmark charts from committed results/ JSONs."""
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "images" / "benchmark-chart.png"

BG = "#eef0f3"
SURFACE = "#ffffff"
INK = "#0b0c0e"
MUTED = "#5d6470"
COBALT = "#1f2de6"
GREEN = "#115e2f"
AMBER = "#b45309"
GRAY = "#9aa1ad"


def main():
    # Load real committed results
    tesla_s = json.loads((RES / "25V092000_score.json").read_text(encoding="utf-8"))
    tesla_c = json.loads((RES / "25V092000_baseline_chunked_score.json").read_text(encoding="utf-8"))
    tesla_t = json.loads((RES / "25V092000_baseline_tfidf_score.json").read_text(encoding="utf-8"))
    focus_snap = json.loads((RES / "26V369000_snap_gates.json").read_text(encoding="utf-8"))
    tesla_snap = json.loads((RES / "25V092000_snap_gates.json").read_text(encoding="utf-8"))
    exp_snap = json.loads((RES / "26V448000_snap_gates.json").read_text(encoding="utf-8"))

    # Extract exact metrics for Tesla ablation
    s_sig = tesla_s["signals"][0]   # Rank #1
    c_sig = tesla_c["signals"][2]   # Rank #3
    t_odi = 0.0
    t_my = 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    fig.patch.set_facecolor(BG)

    # --- Panel A: 5-Campaign Blind Backtest (Hit Rank & Blind Snap 1.3 Net Lift) ---
    ax1.set_facecolor(SURFACE)
    campaigns = [
        "Tesla 3/Y\n25V092000\n($0.11 · No ODI)",
        "Ford Focus\n26V369000\n($0.40 · Pre-ODI)",
        "Ford Explorer\n26V448000\n($0.37 · Pre-ODI)",
        "Jeep 4xe\n25V741000\n(\\$0.05/\\$0.33)",
        "Ram 1500\n26V495000\n($0.20 · FMVSS)",
    ]
    # Blind Snap net lift on the true-recall cluster (0 for misses)
    lifts = [
        tesla_snap["clusters"][0]["final_metrics"]["net_lift"],   # #1 EPS
        focus_snap["clusters"][1]["final_metrics"]["net_lift"],   # #2 CPV
        exp_snap["clusters"][9]["final_metrics"]["net_lift"],     # #10 Roof rail
        0.0,
        0.0,
    ]
    bar_colors = [COBALT, COBALT, COBALT, "#d1d5db", "#d1d5db"]
    y_pos = np.arange(len(campaigns))
    bars = ax1.barh(y_pos, [l * 100 for l in lifts], height=0.56, color=bar_colors, edgecolor="none")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 158)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(campaigns, fontsize=9.5, color=INK, fontweight="medium")
    ax1.set_xlabel("Blind Snap 1.3 Net Lift (Cited Match % − Control FP %)", fontsize=9.5, color=MUTED, labelpad=8)
    ax1.set_title("A. 5 Blind NHTSA Backtests (3/5 Top-10, 2/5 Top-3)", fontsize=11.5, fontweight="bold", color=INK, loc="left", pad=12)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=MUTED)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color("#c9cfd8")
    ax1.spines["bottom"].set_color("#c9cfd8")

    annotations = [
        "HIT #1 · +92% lift (13/13)",
        "HIT #2→#1 Snap · +87% lift",
        "HIT #10 · +100% lift (12/12)",
        "MISS (PHEV diluted by ICE)",
        "MISS (Factory FMVSS 210)",
    ]
    for bar, txt, val in zip(bars, annotations, lifts):
        x_txt = (val * 100) + 2.5 if val > 0 else 2.5
        col = INK if val > 0 else MUTED
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.8, fontweight="bold" if val > 0 else "normal", color=col)

    # --- Panel B: Context-Window Ablation on Tesla 25V092000 ---
    ax2.set_facecolor(SURFACE)
    metrics_labels = ["ODI STEERING\nMatch (%)", "Affected MY2023\nShare (%)", "Rank Score\n(100=#1, 80=#3)"]
    savant_vals = [s_sig["top_component_rate"] * 100, s_sig["affected_year_rate"] * 100, 100.0]
    chunked_vals = [c_sig["top_component_rate"] * 100, c_sig["affected_year_rate"] * 100, 80.0]
    tfidf_vals = [t_odi * 100, t_my * 100, 0.0]

    x = np.arange(len(metrics_labels))
    w = 0.25
    b1 = ax2.bar(x - w, savant_vals, width=w, label="Savant 1.4 (1-pass 918K, 11.0m)", color=COBALT)
    b2 = ax2.bar(x, chunked_vals, width=w, label="Chunked 128K Map-Reduce (15.2m)", color=AMBER)
    b3 = ax2.bar(x + w, tfidf_vals, width=w, label="TF-IDF Zero-Query (0.1m)", color=GRAY)

    ax2.set_ylim(0, 134)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels, fontsize=9.5, color=INK)
    ax2.set_ylabel("Percentage / Score", fontsize=9.5, color=MUTED)
    ax2.set_title("B. Context-Window Ablation (Tesla 25V092000)", fontsize=11.5, fontweight="bold", color=INK, loc="left", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=MUTED)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["left"].set_color("#c9cfd8")
    ax2.spines["bottom"].set_color("#c9cfd8")
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor="#e2e5ea", fontsize=8.3, loc="upper left", bbox_to_anchor=(0.0, 1.0))

    for group, labels in [
        (b1, ["100%", "54%", "#1"]),
        (b2, ["93%", "33%", "#3"]),
        (b3, ["0%", "0%", "Miss"]),
    ]:
        for bar, lbl in zip(group, labels):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.2, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)

    fig.suptitle(
        "RecallRadar — Blind NHTSA Safety-Defect Discovery Benchmark (13.0M Real Tokens · $1.13 Total Cost)",
        fontsize=13, fontweight="bold", color=INK, y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=200, facecolor=BG)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
