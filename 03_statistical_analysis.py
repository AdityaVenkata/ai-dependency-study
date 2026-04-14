"""
03_statistical_analysis.py
---------------------------
Runs statistical hypothesis testing and generates publication-quality figures.

Tests:
  - Mann-Whitney U test: Early vs Late for each behavioral signal
  - Effect size (rank-biserial correlation)
  - Kruskal-Wallis across all three stages

Figures generated:
  1. Box plots: signal distributions by dependency stage
  2. Bar chart: mean signals with error bars
  3. Heatmap: correlation between signals
  4. Summary table: statistical test results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from pathlib import Path


# ── Config ────────────────────────────────────────────────────────────────────
SIGNALS = [
    "prompt_length",
    "specificity_score",
    "attempt_rate",
    "skepticism_rate",
    "context_richness",
]

SIGNAL_LABELS = {
    "prompt_length": "Prompt Length\n(word count)",
    "specificity_score": "Specificity\nScore",
    "attempt_rate": "Attempt\nRate",
    "skepticism_rate": "Skepticism\nRate",
    "context_richness": "Context\nRichness",
}

STAGE_ORDER = ["early", "mid", "late"]

COLORS = {
    "early": "#2563EB",
    "mid": "#F59E0B",
    "late": "#EF4444",
}

Path("results/figures").mkdir(parents=True, exist_ok=True)


# ── Statistical helpers ───────────────────────────────────────────────────────

def mann_whitney_effect_size(x, y):
    """Rank-biserial correlation as effect size for Mann-Whitney U."""
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    n1, n2 = len(x), len(y)
    r = 1 - (2 * u_stat) / (n1 * n2)
    return r


def run_statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    early = df[df["persona"] == "early"]
    mid   = df[df["persona"] == "mid"]
    late  = df[df["persona"] == "late"]

    results = []
    for signal in SIGNALS:
        e, m, l = early[signal].values, mid[signal].values, late[signal].values

        # Mann-Whitney U: Early vs Late (main hypothesis test)
        u_stat, p_val = stats.mannwhitneyu(e, l, alternative="two-sided")
        effect_r = mann_whitney_effect_size(e, l)

        # Kruskal-Wallis across all three
        kw_stat, kw_p = stats.kruskal(e, m, l)

        results.append({
            "Signal": signal.replace("_", " ").title(),
            "Early Mean": round(e.mean(), 3),
            "Mid Mean": round(m.mean(), 3),
            "Late Mean": round(l.mean(), 3),
            "Direction": "Decreases" if l.mean() < e.mean() else "Increases",
            "MW U-stat (E vs L)": round(u_stat, 1),
            "MW p-value": round(p_val, 4),
            "Effect Size (r)": round(effect_r, 3),
            "Significant (p<0.05)": "Yes" if p_val < 0.05 else "No",
            "KW p-value": round(kw_p, 4),
        })

    return pd.DataFrame(results)


# ── Figures ───────────────────────────────────────────────────────────────────

def plot_boxplots(df: pd.DataFrame):
    fig, axes = plt.subplots(1, len(SIGNALS), figsize=(16, 5))
    fig.suptitle(
        "Behavioral Dependency Signals Across AI Usage Stages",
        fontsize=14, fontweight="bold", y=1.02
    )

    for ax, signal in zip(axes, SIGNALS):
        data = [df[df["persona"] == stage][signal].values for stage in STAGE_ORDER]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=2))

        for patch, stage in zip(bp["boxes"], STAGE_ORDER):
            patch.set_facecolor(COLORS[stage])
            patch.set_alpha(0.75)

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Early", "Mid", "Late"], fontsize=10)
        ax.set_title(SIGNAL_LABELS[signal], fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    patches = [mpatches.Patch(color=COLORS[s], alpha=0.75, label=s.title())
               for s in STAGE_ORDER]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), fontsize=10)

    plt.tight_layout()
    plt.savefig("results/figures/01_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/figures/01_boxplots.png")


def plot_means_bar(df: pd.DataFrame):
    fig, axes = plt.subplots(1, len(SIGNALS), figsize=(16, 5))
    fig.suptitle(
        "Mean Behavioral Signals by Dependency Stage (with 95% CI)",
        fontsize=14, fontweight="bold", y=1.02
    )

    for ax, signal in zip(axes, SIGNALS):
        means, cis = [], []
        for stage in STAGE_ORDER:
            vals = df[df["persona"] == stage][signal].values
            means.append(vals.mean())
            ci = stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1)
            cis.append(ci)

        bars = ax.bar(STAGE_ORDER, means, yerr=cis, capsize=5,
                      color=[COLORS[s] for s in STAGE_ORDER], alpha=0.8,
                      error_kw=dict(elinewidth=1.5, ecolor="black"))

        ax.set_title(SIGNAL_LABELS[signal], fontsize=10, fontweight="bold")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Early", "Mid", "Late"], fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("results/figures/02_means_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/figures/02_means_bar.png")


def plot_dependency_index(df: pd.DataFrame):
    """Compute a composite dependency index and plot trend across stages."""

    # Normalize each signal 0-1 then combine into a single dependency score
    # Higher = more dependent behavior
    df = df.copy()
    for signal in SIGNALS:
        mn, mx = df[signal].min(), df[signal].max()
        if mx > mn:
            df[f"{signal}_norm"] = (df[signal] - mn) / (mx - mn)
        else:
            df[f"{signal}_norm"] = 0.5

    # Dependency signals: prompt_length and specificity go DOWN with dependency
    # attempt_rate, skepticism_rate, context_richness go DOWN with dependency
    # So invert all of them for a "dependency" composite
    df["dependency_index"] = (
        (1 - df["prompt_length_norm"]) * 0.2 +
        (1 - df["specificity_score_norm"]) * 0.25 +
        (1 - df["attempt_rate_norm"]) * 0.25 +
        (1 - df["skepticism_rate_norm"]) * 0.15 +
        (1 - df["context_richness_norm"]) * 0.15
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    means = [df[df["persona"] == s]["dependency_index"].mean() for s in STAGE_ORDER]
    sems  = [stats.sem(df[df["persona"] == s]["dependency_index"].values) for s in STAGE_ORDER]

    ax.plot([1, 2, 3], means, "o-", color="#2563EB", linewidth=2.5,
            markersize=10, markerfacecolor="white", markeredgewidth=2.5)
    ax.fill_between(
        [1, 2, 3],
        [m - s for m, s in zip(means, sems)],
        [m + s for m, s in zip(means, sems)],
        alpha=0.15, color="#2563EB"
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Early Stage\n(New User)", "Mid Stage\n(Moderate User)",
                         "Late Stage\n(Heavy User)"], fontsize=11)
    ax.set_ylabel("Composite Dependency Index", fontsize=11)
    ax.set_title(
        "Cognitive Offloading Increases Progressively with AI Usage Stage",
        fontsize=13, fontweight="bold", pad=15
    )
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate with values
    for x, mean in zip([1, 2, 3], means):
        ax.annotate(f"{mean:.2f}", (x, mean),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=11, fontweight="bold", color="#2563EB")

    plt.tight_layout()
    plt.savefig("results/figures/03_dependency_index.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/figures/03_dependency_index.png")


def plot_stats_table(stats_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.axis("off")

    display_cols = [
        "Signal", "Early Mean", "Mid Mean", "Late Mean",
        "Direction", "MW p-value", "Effect Size (r)", "Significant (p<0.05)"
    ]
    table_data = stats_df[display_cols].values.tolist()
    col_labels = display_cols

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    # Style header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#1e3a5f")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Color significant rows
    for i, row in stats_df.iterrows():
        color = "#dcfce7" if row["Significant (p<0.05)"] == "Yes" else "#fef9c3"
        for j in range(len(display_cols)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title(
        "Statistical Test Results: Early vs Late Dependency Stage (Mann-Whitney U)",
        fontsize=12, fontweight="bold", pad=20
    )

    plt.tight_layout()
    plt.savefig("results/figures/04_stats_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/figures/04_stats_table.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df = pd.read_csv("results/metrics.csv")

    print("Running statistical tests...\n")
    stats_df = run_statistical_tests(df)

    stats_df.to_csv("results/statistical_results.csv", index=False)
    print(stats_df.to_string(index=False))
    print("\nSaved: results/statistical_results.csv")

    print("\nGenerating figures...")
    plot_boxplots(df)
    plot_means_bar(df)
    plot_dependency_index(df)
    plot_stats_table(stats_df)

    print("\nAll figures saved to results/figures/")
    print("\nKey findings:")
    sig = stats_df[stats_df["Significant (p<0.05)"] == "Yes"]
    if len(sig) > 0:
        for _, row in sig.iterrows():
            print(f"  - {row['Signal']}: {row['Direction']} significantly "
                  f"(p={row['MW p-value']}, r={row['Effect Size (r)']})")
    else:
        print("  No significant differences found -- check data quality.")


if __name__ == "__main__":
    main()
