"""
02 — Exploratory Data Analysis (EDA)
=====================================
Generates 4 publication-quality EDA figures for the thesis:

  Fig 1 — PPV Distribution: raw (right-skewed) + log-transformed (normal)
  Fig 2 — Log-log scatter: Scaled Distance vs PPV with CMRI overlay
  Fig 3 — Pearson correlation heatmap (lower triangle, coolwarm)
  Fig 4 — Pairwise scatter matrix: Max Charge, Distance, SD, PPV

Inputs : data/blast_vibration_dataset.csv
Outputs: figures/fig01_ppv_distribution.png
         figures/fig02_sd_vs_ppv_loglog.png
         figures/fig03_correlation_heatmap.png
         figures/fig04_pairwise_scatter.png

Run: python src/02_eda.py
"""

import sys, os
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from src.utils import (DATA_DIR, FIGURES_DIR, NAVY, ORANGE, LIGHT_BLUE,
                        CMRI_K, CMRI_ALPHA, FEATURES, setup_plot_style,
                        print_header, print_done)


def main():
    print_header("STEP 2: Exploratory Data Analysis")
    setup_plot_style()

    df = pd.read_csv(DATA_DIR / "blast_vibration_dataset.csv")
    print(f"  Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 1 — PPV Distribution: raw + log-transformed
    # ═══════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Raw PPV
    axes[0].hist(df["PPV_mm_per_s"], bins=30, color=ORANGE, edgecolor="white",
                 alpha=0.85, zorder=3)
    axes[0].axvline(df["PPV_mm_per_s"].mean(), color=NAVY, ls="--", lw=1.5,
                    label=f'Mean = {df["PPV_mm_per_s"].mean():.1f} mm/s')
    axes[0].axvline(df["PPV_mm_per_s"].median(), color="#2196F3", ls=":",
                    lw=1.5, label=f'Median = {df["PPV_mm_per_s"].median():.1f} mm/s')
    axes[0].set_xlabel("PPV (mm/s)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Raw PPV Distribution (Right-Skewed)", color=NAVY)
    axes[0].legend(fontsize=9)

    # Right: Log-transformed PPV
    log_ppv = np.log1p(df["PPV_mm_per_s"])
    axes[1].hist(log_ppv, bins=30, color=NAVY, edgecolor="white",
                 alpha=0.85, zorder=3)
    axes[1].axvline(log_ppv.mean(), color=ORANGE, ls="--", lw=1.5,
                    label=f'Mean = {log_ppv.mean():.2f}')
    axes[1].set_xlabel("log₁ₚ(PPV)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Log-Transformed PPV (Near-Normal)", color=NAVY)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig01_ppv_distribution.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 1 — PPV distribution saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 2 — Log-log scatter: Scaled Distance vs PPV + CMRI line
    # ═══════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(10, 7))

    scatter = ax.scatter(df["Scaled_Distance"], df["PPV_mm_per_s"],
                         c=df["Maximum_Charge_Per_Delay_kg"],
                         cmap="YlOrRd", s=35, alpha=0.7, edgecolors="grey",
                         linewidth=0.4, zorder=3)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Max Charge per Delay (kg)", fontsize=11)

    # CMRI empirical line
    sd_range = np.linspace(df["Scaled_Distance"].min(),
                           df["Scaled_Distance"].max(), 200)
    ppv_cmri = CMRI_K * np.power(sd_range, -CMRI_ALPHA)
    ax.plot(sd_range, ppv_cmri, 'k--', lw=2.0, alpha=0.8,
            label=f'CMRI: PPV = {CMRI_K}×SD$^{{-{CMRI_ALPHA}}}$')

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Scaled Distance (D/√Q)")
    ax.set_ylabel("PPV (mm/s)")
    ax.set_title("Scaled Distance vs PPV (Log-Log) with CMRI Predictor", color=NAVY)
    ax.legend(loc="upper right", fontsize=11)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig02_sd_vs_ppv_loglog.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 2 — SD vs PPV log-log scatter saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 3 — Correlation Heatmap (lower triangle)
    # ═══════════════════════════════════════════════════════════════════
    cols = FEATURES + ["PPV_mm_per_s"]
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Pearson Correlation Matrix (Lower Triangle)", color=NAVY,
                 pad=15)
    # Rotate labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig03_correlation_heatmap.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 3 — Correlation heatmap saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 4 — Pairwise Scatter Matrix
    # ═══════════════════════════════════════════════════════════════════
    pair_cols = ["Maximum_Charge_Per_Delay_kg", "Distance_m",
                 "Scaled_Distance", "PPV_mm_per_s"]
    pair_df = df[pair_cols].copy()
    pair_df.columns = ["Max Charge (kg)", "Distance (m)",
                       "Scaled Distance", "PPV (mm/s)"]

    g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                     plot_kws={"s": 20, "alpha": 0.6, "color": NAVY,
                               "edgecolor": "white", "linewidth": 0.3},
                     diag_kws={"color": ORANGE, "fill": True, "alpha": 0.6})
    g.figure.suptitle("Pairwise Feature Relationships", y=1.02,
                      fontsize=14, fontweight="bold", color=NAVY)

    plt.tight_layout()
    g.savefig(FIGURES_DIR / "fig04_pairwise_scatter.png", dpi=150,
              bbox_inches="tight")
    plt.close()
    print_done("Fig 4 — Pairwise scatter matrix saved")

    # Print key statistics
    print(f"\n  Key EDA Statistics:")
    print(f"  {'─'*50}")
    print(f"  PPV skewness (raw):  {df['PPV_mm_per_s'].skew():.3f}")
    print(f"  PPV skewness (log):  {log_ppv.skew():.3f}")
    print(f"  Top correlations with PPV:")
    ppv_corr = corr["PPV_mm_per_s"].drop("PPV_mm_per_s").abs().sort_values(ascending=False)
    for feat, val in ppv_corr.head(5).items():
        print(f"    {feat:40s} |r| = {val:.3f}")
    print()


if __name__ == "__main__":
    main()
