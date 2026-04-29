"""
08 — Multi-Output Prediction & Advanced Figures
=================================================
Evaluates the MultiOutput Random Forest model on PPV, Dominant
Frequency, and Duration, and generates multi-output figures.

  Fig 13 — Three Actual vs Predicted plots (PPV, Freq, Duration)
  Fig 14 — Dominant frequency histogram with DGMS IS:6922 bands
  Fig 15 — PPV vs Dominant Frequency scatter with DGMS limit curve

Inputs : models/MultiOutput_RF.pkl, data/blast_vibration_dataset.csv
Outputs: figures/fig13_multioutput_predictions.png
         figures/fig14_frequency_distribution.png
         figures/fig15_ppv_vs_frequency.png
         results/multioutput_predictions.csv

Run: python src/08_multioutput_prediction.py
"""

import sys, os
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from src.utils import (DATA_DIR, MODELS_DIR, FIGURES_DIR, RESULTS_DIR,
                        FEATURES, ALL_TARGETS, NAVY, ORANGE,
                        ZONE_SAFE, ZONE_CAUTION, ZONE_WARNING, ZONE_DANGER,
                        compute_metrics, setup_plot_style,
                        print_header, print_done)


def main():
    print_header("STEP 8: Multi-Output Prediction")
    setup_plot_style()

    # Load model and data
    mo_model = joblib.load(MODELS_DIR / "MultiOutput_RF.pkl")
    data = joblib.load(MODELS_DIR / "train_test_data.pkl")
    df = pd.read_csv(DATA_DIR / "blast_vibration_dataset.csv")

    X_test = data["X_test_mo"]
    y_test = data["y_test_mo"]

    # Predict
    y_pred = mo_model.predict(X_test)

    # Metrics per target
    target_labels = ["PPV (mm/s)", "Frequency (Hz)", "Duration (ms)"]
    print(f"\n  {'Target':<20s} {'R²':>8s} {'RMSE':>10s} {'MAE':>10s}")
    print(f"  {'─'*50}")

    for i, (target, label) in enumerate(zip(ALL_TARGETS, target_labels)):
        m = compute_metrics(y_test[:, i], y_pred[:, i])
        print(f"  {label:<20s} {m['R2']:>8.4f} {m['RMSE']:>10.4f} {m['MAE']:>10.4f}")

    # Save predictions
    mo_df = pd.DataFrame({
        "Actual_PPV": y_test[:, 0], "Predicted_PPV": y_pred[:, 0],
        "Actual_Frequency": y_test[:, 1], "Predicted_Frequency": y_pred[:, 1],
        "Actual_Duration": y_test[:, 2], "Predicted_Duration": y_pred[:, 2],
    })
    mo_df.to_csv(RESULTS_DIR / "multioutput_predictions.csv", index=False)

    # ═══════════════════════════════════════════════════════════════════
    # Fig 13 — Three Actual vs Predicted Plots
    # ═══════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    colors_fig = [ORANGE, NAVY, '#28a745']

    for ax, i, label, clr in zip(axes, range(3), target_labels, colors_fig):
        yt = y_test[:, i]
        yp = y_pred[:, i]
        m = compute_metrics(yt, yp)

        ax.scatter(yt, yp, c=clr, s=35, alpha=0.6,
                   edgecolors="white", linewidth=0.3, zorder=3)

        lims = [min(yt.min(), yp.min()) * 0.9,
                max(yt.max(), yp.max()) * 1.1]
        ax.plot(lims, lims, 'r--', lw=1.5, alpha=0.7)

        ax.set_xlabel(f"Actual {label}")
        ax.set_ylabel(f"Predicted {label}")
        ax.set_title(f"{label}\nR²={m['R2']:.4f} | RMSE={m['RMSE']:.2f}",
                     color=NAVY)
        ax.set_aspect('equal')

    plt.suptitle("Multi-Output Model — Actual vs Predicted", fontsize=15,
                 fontweight='bold', color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig13_multioutput_predictions.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 13 — Multi-output predictions saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 14 — Dominant Frequency Distribution with DGMS Bands
    # ═══════════════════════════════════════════════════════════════════
    freq_all = df["Dominant_Frequency_Hz"]

    fig, ax = plt.subplots(figsize=(11, 6))

    # DGMS IS:6922 frequency bands
    ax.axvspan(2, 8, alpha=0.12, color='#e74c3c', label='Low Freq (< 8 Hz) — Most Damaging')
    ax.axvspan(8, 25, alpha=0.10, color='#f39c12', label='Mid Freq (8–25 Hz) — Moderate')
    ax.axvspan(25, 55, alpha=0.08, color='#27ae60', label='High Freq (> 25 Hz) — Least Damaging')

    ax.hist(freq_all, bins=30, color=NAVY, edgecolor="white",
            alpha=0.85, zorder=3)

    ax.set_xlabel("Dominant Frequency (Hz)")
    ax.set_ylabel("Count")
    ax.set_title("Dominant Frequency Distribution with DGMS IS:6922 Bands",
                 color=NAVY)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig14_frequency_distribution.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 14 — Frequency distribution saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 15 — PPV vs Dominant Frequency with DGMS Limit Curve
    # ═══════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(11, 7))

    scatter = ax.scatter(df["Dominant_Frequency_Hz"], df["PPV_mm_per_s"],
                         c=df["PPV_mm_per_s"], cmap="YlOrRd", s=35,
                         alpha=0.7, edgecolors="grey", linewidth=0.3,
                         zorder=3)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("PPV (mm/s)", fontsize=11)

    # DGMS IS:6922 frequency-dependent limit curve (residential)
    # Low freq (<8 Hz): 5 mm/s, Mid (8-25): 10 mm/s, High (>25): 15 mm/s
    freq_range = np.array([2, 8, 8, 25, 25, 55])
    ppv_limits = np.array([5, 5, 10, 10, 15, 15])
    ax.plot(freq_range, ppv_limits, color='red', lw=2.5, ls='-',
            label='DGMS IS:6922 Limit (Residential)', zorder=5)

    # Shade above limit
    ax.fill_between(freq_range, ppv_limits, 200, alpha=0.05, color='red')

    ax.set_xlabel("Dominant Frequency (Hz)")
    ax.set_ylabel("PPV (mm/s)")
    ax.set_title("PPV vs Dominant Frequency — DGMS IS:6922 Compliance",
                 color=NAVY)
    ax.set_ylim(0, min(df["PPV_mm_per_s"].max() * 1.1, 200))
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig15_ppv_vs_frequency.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 15 — PPV vs Frequency scatter saved")

    # Print summary
    print(f"\n  Frequency Band Distribution:")
    low = (freq_all < 8).sum()
    mid = ((freq_all >= 8) & (freq_all < 25)).sum()
    high = (freq_all >= 25).sum()
    print(f"    Low  (<8 Hz):  {low} records ({low/len(freq_all)*100:.1f}%)")
    print(f"    Mid  (8-25):   {mid} records ({mid/len(freq_all)*100:.1f}%)")
    print(f"    High (>25 Hz): {high} records ({high/len(freq_all)*100:.1f}%)")
    print()


if __name__ == "__main__":
    main()
