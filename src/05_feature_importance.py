"""
05 — Feature Importance & Residual Analysis
=============================================
Generates feature importance and residual analysis figures:

  Fig 7 — Horizontal bar: Random Forest MDI feature importance
  Fig 8 — Residual analysis for XGBoost (residuals vs fitted + histogram)

Inputs : models/*.pkl
Outputs: figures/fig07_feature_importance.png
         figures/fig08_residual_analysis.png
         results/feature_importance.csv

Run: python src/05_feature_importance.py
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

from src.utils import (MODELS_DIR, FIGURES_DIR, RESULTS_DIR, FEATURES,
                        NAVY, ORANGE, LIGHT_BLUE, setup_plot_style,
                        compute_metrics, print_header, print_done)


def main():
    print_header("STEP 5: Feature Importance & Residual Analysis")
    setup_plot_style()

    # Load models and data
    data = joblib.load(MODELS_DIR / "train_test_data.pkl")
    rf_model = joblib.load(MODELS_DIR / "Random_Forest.pkl")
    xgb_model = joblib.load(MODELS_DIR / "XGBoost.pkl")

    X_test = data["X_test"]
    y_test_log = data["y_test"]
    y_test = np.expm1(y_test_log)

    # ═══════════════════════════════════════════════════════════════════
    # Fig 7 — Random Forest Feature Importance (MDI)
    # ═══════════════════════════════════════════════════════════════════
    importances = rf_model.feature_importances_
    feat_names = [f.replace("_", " ").replace(" kg", "\n(kg)").replace(" m", "\n(m)")
                  .replace(" gcc", "\n(g/cc)") for f in FEATURES]

    # Sort by importance
    idx = np.argsort(importances)
    sorted_imp = importances[idx]
    sorted_names = [feat_names[i] for i in idx]
    sorted_feats = [FEATURES[i] for i in idx]

    # Colors: top feature in ORANGE, rest in NAVY
    colors = [NAVY] * len(idx)
    colors[-1] = ORANGE

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(range(len(idx)), sorted_imp, color=colors,
                   edgecolor="white", height=0.7, zorder=3)

    # Annotate dominant feature
    ax.annotate(f"Dominant Feature\n({sorted_imp[-1]*100:.1f}%)",
                xy=(sorted_imp[-1], len(idx)-1),
                xytext=(sorted_imp[-1] - 0.05, len(idx)-2.5),
                fontsize=10, fontweight='bold', color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))

    # Value labels
    for bar, val in zip(bars, sorted_imp):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=9)

    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels(sorted_names, fontsize=9)
    ax.set_xlabel("Mean Decrease in Impurity (MDI)")
    ax.set_title("Random Forest — Feature Importance", color=NAVY)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig07_feature_importance.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 7 — Feature importance saved")

    # Save feature importance CSV
    fi_df = pd.DataFrame({
        "Feature": [FEATURES[i] for i in np.argsort(importances)[::-1]],
        "Importance": np.sort(importances)[::-1]
    })
    fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # ═══════════════════════════════════════════════════════════════════
    # Fig 8 — Residual Analysis for XGBoost
    # ═══════════════════════════════════════════════════════════════════
    y_pred_log = xgb_model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_pred = np.clip(y_pred, 0, None)
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Residuals vs Fitted
    ax = axes[0]
    ax.scatter(y_pred, residuals, c=NAVY, s=35, alpha=0.6,
               edgecolors="white", linewidth=0.3, zorder=3)
    ax.axhline(y=0, color='red', ls='-', lw=1.5, alpha=0.7)
    std_r = np.std(residuals)
    ax.axhline(y=std_r, color=ORANGE, ls='--', lw=1, alpha=0.6,
               label=f'+1σ = {std_r:.2f}')
    ax.axhline(y=-std_r, color=ORANGE, ls='--', lw=1, alpha=0.6,
               label=f'−1σ = {-std_r:.2f}')
    ax.fill_between([y_pred.min()-5, y_pred.max()+5], -std_r, std_r,
                    alpha=0.06, color=ORANGE)
    ax.set_xlabel("Fitted PPV (mm/s)")
    ax.set_ylabel("Residual (mm/s)")
    ax.set_title("Residuals vs Fitted Values", color=NAVY)
    ax.legend(fontsize=9)

    # Right: Residual Histogram
    ax = axes[1]
    ax.hist(residuals, bins=25, color=NAVY, edgecolor="white",
            alpha=0.85, zorder=3, density=True)
    ax.axvline(x=0, color='red', ls='-', lw=1.5)
    ax.axvline(x=std_r, color=ORANGE, ls='--', lw=1, alpha=0.7)
    ax.axvline(x=-std_r, color=ORANGE, ls='--', lw=1, alpha=0.7)

    # Overlay normal curve
    from scipy import stats
    x_norm = np.linspace(residuals.min(), residuals.max(), 100)
    ax.plot(x_norm, stats.norm.pdf(x_norm, 0, std_r),
            color=ORANGE, lw=2, label=f'N(0, {std_r:.2f}²)')

    ax.set_xlabel("Residual (mm/s)")
    ax.set_ylabel("Density")
    ax.set_title("Residual Distribution", color=NAVY)
    ax.legend(fontsize=9)

    plt.suptitle("XGBoost — Residual Analysis", fontsize=15,
                 fontweight='bold', color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig08_residual_analysis.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 8 — Residual analysis saved")

    # Print summary
    metrics = compute_metrics(y_test, y_pred)
    print(f"\n  XGBoost Residual Stats:")
    print(f"    Mean residual:  {np.mean(residuals):.4f} mm/s")
    print(f"    Std residual:   {std_r:.4f} mm/s")
    print(f"    Max |residual|: {np.max(np.abs(residuals)):.4f} mm/s")
    print(f"\n  Top 3 Important Features:")
    for _, row in fi_df.head(3).iterrows():
        print(f"    {row['Feature']:40s} {row['Importance']:.4f}")
    print()


if __name__ == "__main__":
    main()
