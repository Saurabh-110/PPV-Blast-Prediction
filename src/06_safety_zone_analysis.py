"""
06 — Safety Zone Analysis (DGMS Compliance)
=============================================
Computes DGMS-compliant safe distances for various charge levels and
structure types, and generates the safety zone visualization.

  Fig 9 — PPV vs Distance curves for Q=100,200,300,400,500 kg with
           DGMS horizontal limit lines and shaded safe zones

DGMS Limits (IS:6922):
  - Residential / Kutcha:  5 mm/s
  - Industrial / RCC:     10 mm/s
  - Heritage / Sensitive: 25 mm/s  (per frequency band)

Inputs : None (uses CMRI formula directly)
Outputs: figures/fig09_safety_zones.png
         results/safe_distances.csv

Run: python src/06_safety_zone_analysis.py
"""

import sys, os
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.utils import (FIGURES_DIR, RESULTS_DIR, NAVY, ORANGE,
                        ZONE_SAFE, ZONE_CAUTION, ZONE_WARNING, ZONE_DANGER,
                        CMRI_K, CMRI_ALPHA, cmri_ppv,
                        setup_plot_style, print_header, print_done)


def safe_distance(Q, ppv_limit, K=CMRI_K, alpha=CMRI_ALPHA):
    """
    Compute minimum safe distance for given charge and PPV limit.
    From PPV = K × (D/√Q)^(-α), solve for D:
      D = √Q × (PPV_limit / K)^(-1/α)
    """
    sd_limit = (ppv_limit / K) ** (-1.0 / alpha)
    return np.sqrt(Q) * sd_limit


def main():
    print_header("STEP 6: Safety Zone Analysis (DGMS)")
    setup_plot_style()

    charges = [100, 200, 300, 400, 500]
    limits = {"Residential (5 mm/s)": 5.0,
              "Industrial (10 mm/s)": 10.0,
              "Sensitive (25 mm/s)": 25.0}

    # ── Compute Safe Distances Table ─────────────────────────────────
    rows = []
    for Q in charges:
        row = {"Charge_kg": Q}
        for lbl, lim in limits.items():
            d = safe_distance(Q, lim)
            row[lbl] = round(d, 1)
        rows.append(row)

    sd_df = pd.DataFrame(rows)
    sd_df.to_csv(RESULTS_DIR / "safe_distances.csv", index=False)
    print_done("Safe distances table computed and saved")

    print(f"\n  DGMS Safe Distances (metres):")
    print(f"  {sd_df.to_string(index=False)}")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 9 — PPV vs Distance with DGMS Safety Zones
    # ═══════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(12, 7))
    distances = np.linspace(50, 1500, 500)

    # Color palette for charge levels
    charge_colors = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e']

    for Q, color in zip(charges, charge_colors):
        ppv_vals = cmri_ppv(distances, Q)
        ax.plot(distances, ppv_vals, lw=2.5, color=color,
                label=f'Q = {Q} kg', zorder=4)

    # DGMS horizontal limit lines
    dgms_lines = [(5, "Residential Limit (5 mm/s)", "#E24B4A", "-"),
                  (10, "Industrial/RCC Limit (10 mm/s)", "#BA7517", "--"),
                  (25, "Sensitive Limit (25 mm/s)", "#791F1F", ":")]

    for lim, lbl, clr, ls in dgms_lines:
        ax.axhline(y=lim, color=clr, ls=ls, lw=2, alpha=0.8, label=lbl, zorder=3)

    # Shaded safe zones
    ax.fill_between(distances, 0, 5, alpha=0.08, color=ZONE_SAFE,
                    label="Safe Zone (PPV ≤ 5)")
    ax.fill_between(distances, 5, 10, alpha=0.06, color=ZONE_CAUTION)
    ax.fill_between(distances, 10, 25, alpha=0.05, color=ZONE_WARNING)

    ax.set_xlabel("Distance from Blast (m)")
    ax.set_ylabel("PPV (mm/s)")
    ax.set_title("PPV Attenuation with Distance — DGMS Safety Zones", color=NAVY)
    ax.set_ylim(0, 80)
    ax.set_xlim(50, 1500)
    ax.legend(loc="upper right", fontsize=9, ncol=2)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig09_safety_zones.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 9 — Safety zone chart saved")
    print()


if __name__ == "__main__":
    main()
