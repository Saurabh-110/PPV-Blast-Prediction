"""
07 — SHAP Explainability Analysis
===================================
Computes SHAP values for the XGBoost model and generates
explainability visualizations:

  Fig 10 — SHAP beeswarm summary plot (manual implementation)
  Fig 11 — SHAP waterfall for highest-PPV blast
  Fig 12 — SHAP dependence: Scaled Distance vs SHAP value

Inputs : models/XGBoost.pkl, models/train_test_data.pkl
Outputs: figures/fig10_shap_beeswarm.png
         figures/fig11_shap_waterfall.png
         figures/fig12_shap_dependence.png
         results/shap_values.csv

Run: python src/07_shap_analysis.py
"""

import sys, os
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import joblib
import shap

from src.utils import (MODELS_DIR, FIGURES_DIR, RESULTS_DIR, FEATURES,
                        NAVY, ORANGE, setup_plot_style,
                        print_header, print_done)


def main():
    print_header("STEP 7: SHAP Explainability Analysis")
    setup_plot_style()

    # Load model and data
    xgb_model = joblib.load(MODELS_DIR / "XGBoost.pkl")
    data = joblib.load(MODELS_DIR / "train_test_data.pkl")
    X_test = data["X_test"]
    y_test = np.expm1(data["y_test"])

    X_test_df = pd.DataFrame(X_test, columns=FEATURES)

    # ── Compute SHAP Values ──────────────────────────────────────────
    print("  Computing SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    base_value = explainer.expected_value
    print_done(f"SHAP values computed for {X_test.shape[0]} test samples")

    # Save SHAP values
    shap_df = pd.DataFrame(shap_values, columns=FEATURES)
    shap_df.to_csv(RESULTS_DIR / "shap_values.csv", index=False)

    # Save explainer for Streamlit
    joblib.dump(explainer, MODELS_DIR / "shap_explainer.pkl")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 10 — SHAP Beeswarm Summary Plot (Manual)
    # ═══════════════════════════════════════════════════════════════════
    print("  Generating SHAP beeswarm plot...")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs_shap)  # ascending
    sorted_features = [FEATURES[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = cm.get_cmap("RdBu_r")

    for pos, feat_idx in enumerate(sorted_idx):
        shap_col = shap_values[:, feat_idx]
        feat_col = X_test[:, feat_idx]

        # Normalise feature values to [0, 1] for coloring
        fmin, fmax = feat_col.min(), feat_col.max()
        if fmax - fmin > 0:
            feat_norm = (feat_col - fmin) / (fmax - fmin)
        else:
            feat_norm = np.ones_like(feat_col) * 0.5

        # Add jitter for beeswarm effect
        jitter = np.random.RandomState(42).normal(0, 0.15, len(shap_col))
        y_pos = pos + jitter

        # Color by feature value
        colors = cmap(feat_norm)

        ax.scatter(shap_col, y_pos, c=colors, s=8, alpha=0.6,
                   edgecolors="none", zorder=3)

    ax.axvline(x=0, color='grey', ls='-', lw=0.8, alpha=0.5)

    ax.set_yticks(range(len(sorted_features)))
    feat_labels = [f.replace("_", " ") for f in sorted_features]
    ax.set_yticklabels(feat_labels, fontsize=10)
    ax.set_xlabel("SHAP Value (impact on log₁ₚ(PPV))")
    ax.set_title("SHAP Beeswarm Summary — Feature Impact on PPV Prediction", color=NAVY)

    # Colorbar
    sm = cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6, aspect=30)
    cbar.set_label("Feature Value\n(Low → High)", fontsize=10)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Low", "Mid", "High"])

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_shap_beeswarm.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 10 — SHAP beeswarm saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 11 — SHAP Waterfall for Highest-PPV Blast
    # ═══════════════════════════════════════════════════════════════════
    # Find the sample with highest actual PPV
    max_idx = np.argmax(y_test)
    sample_shap = shap_values[max_idx]
    sample_feat = X_test[max_idx]
    prediction = base_value + sample_shap.sum()

    # Sort by absolute SHAP value
    abs_order = np.argsort(np.abs(sample_shap))
    sorted_shap = sample_shap[abs_order]
    sorted_names = [FEATURES[i] for i in abs_order]
    sorted_vals = sample_feat[abs_order]

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = [ORANGE if s > 0 else '#4393c3' for s in sorted_shap]
    bars = ax.barh(range(len(sorted_shap)), sorted_shap, color=colors,
                   edgecolor="white", height=0.7, zorder=3)

    # Labels
    labels = [f"{n.replace('_',' ')}\n= {v:.1f}" for n, v in
              zip(sorted_names, sorted_vals)]
    ax.set_yticks(range(len(sorted_shap)))
    ax.set_yticklabels(labels, fontsize=9)

    ax.axvline(x=0, color='grey', ls='-', lw=0.8)
    ax.set_xlabel("SHAP Value (contribution to prediction)")
    ax.set_title(f"SHAP Waterfall — Highest PPV Blast\n"
                 f"Base: {base_value:.3f} → Prediction: {prediction:.3f} "
                 f"(PPV ≈ {np.expm1(prediction):.1f} mm/s)", color=NAVY)

    # Annotation for push up / down
    ax.annotate("Increases PPV →", xy=(0.95, 0.02), xycoords='axes fraction',
                fontsize=9, color=ORANGE, ha='right')
    ax.annotate("← Decreases PPV", xy=(0.05, 0.02), xycoords='axes fraction',
                fontsize=9, color='#4393c3', ha='left')

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig11_shap_waterfall.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 11 — SHAP waterfall saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 12 — SHAP Dependence: Scaled Distance vs SHAP value
    # ═══════════════════════════════════════════════════════════════════
    sd_idx = FEATURES.index("Scaled_Distance")
    q_idx = FEATURES.index("Maximum_Charge_Per_Delay_kg")

    sd_values = X_test[:, sd_idx]
    sd_shap = shap_values[:, sd_idx]
    q_values = X_test[:, q_idx]

    fig, ax = plt.subplots(figsize=(10, 7))

    scatter = ax.scatter(sd_values, sd_shap, c=q_values, cmap="YlOrRd",
                         s=40, alpha=0.7, edgecolors="grey", linewidth=0.3,
                         zorder=3)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Max Charge per Delay (kg)", fontsize=11)

    # Polynomial trend line
    z = np.polyfit(sd_values, sd_shap, 3)
    p = np.poly1d(z)
    sd_sorted = np.sort(sd_values)
    ax.plot(sd_sorted, p(sd_sorted), color=NAVY, lw=2.5, ls="--",
            alpha=0.8, label="Polynomial trend (degree 3)")

    ax.axhline(y=0, color='grey', ls='-', lw=0.8, alpha=0.5)
    ax.set_xlabel("Scaled Distance (D/√Q)")
    ax.set_ylabel("SHAP Value")
    ax.set_title("SHAP Dependence — Scaled Distance Effect on PPV", color=NAVY)
    ax.legend(fontsize=10)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig12_shap_dependence.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 12 — SHAP dependence plot saved")

    # Print summary
    print(f"\n  Top SHAP Features (mean |SHAP|):")
    for i in sorted_idx[::-1][:5]:
        print(f"    {FEATURES[i]:40s} {mean_abs_shap[i]:.4f}")
    print()


if __name__ == "__main__":
    main()
