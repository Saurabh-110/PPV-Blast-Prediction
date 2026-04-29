"""
04 — Evaluate Models & Generate Comparison Figures
====================================================
Evaluates all 5 single-output models on the test set, computes metrics
(R², RMSE, MAE, MAPE), and generates comparison visualizations.

  Fig 5 — Model comparison bar charts (R², RMSE, MAPE)
  Fig 6 — Actual vs Predicted scatter (XGBoost + Random Forest)

Inputs : models/*.pkl, data/blast_vibration_dataset.csv
Outputs: figures/fig05_model_comparison.png
         figures/fig06_actual_vs_predicted.png
         results/model_performance.csv
         results/predictions.csv

Run: python src/04_evaluate_models.py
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
import joblib

from src.utils import (MODELS_DIR, FIGURES_DIR, RESULTS_DIR, FEATURES,
                        NAVY, ORANGE, MODEL_COLORS, compute_metrics,
                        setup_plot_style, print_header, print_done)


def main():
    print_header("STEP 4: Model Evaluation")
    setup_plot_style()

    # ── Load data & models ───────────────────────────────────────────
    data = joblib.load(MODELS_DIR / "train_test_data.pkl")
    X_test = data["X_test"]
    X_test_sc = data["X_test_sc"]
    y_test_log = data["y_test"]
    y_test = np.expm1(y_test_log)  # back to original scale

    model_configs = {
        "Linear Regression": {"file": "Linear_Regression.pkl", "scaled": True},
        "SVR":               {"file": "SVR.pkl", "scaled": True},
        "Random Forest":     {"file": "Random_Forest.pkl", "scaled": False},
        "XGBoost":           {"file": "XGBoost.pkl", "scaled": False},
        "ANN (MLP)":         {"file": "ANN_MLP.pkl", "scaled": True}
    }

    results = []
    predictions = {"Actual_PPV": y_test}

    print(f"\n  {'Model':<25s} {'R²':>8s} {'RMSE':>10s} {'MAE':>10s} {'MAPE':>8s}")
    print(f"  {'─'*65}")

    for name, cfg in model_configs.items():
        model = joblib.load(MODELS_DIR / cfg["file"])
        Xt = X_test_sc if cfg["scaled"] else X_test
        y_pred_log = model.predict(Xt)
        y_pred = np.expm1(y_pred_log)
        y_pred = np.clip(y_pred, 0, None)

        metrics = compute_metrics(y_test, y_pred)
        metrics["Model"] = name
        results.append(metrics)
        predictions[name] = y_pred

        print(f"  {name:<25s} {metrics['R2']:>8.4f} {metrics['RMSE']:>10.4f} "
              f"{metrics['MAE']:>10.4f} {metrics['MAPE']:>7.2f}%")

    # Save results
    results_df = pd.DataFrame(results)[["Model", "R2", "RMSE", "MAE", "MAPE"]]
    results_df = results_df.sort_values("R2", ascending=False)
    results_df.to_csv(RESULTS_DIR / "model_performance.csv", index=False)

    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)
    print_done("Metrics and predictions saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 5 — Model Comparison Bar Charts (R², RMSE, MAPE)
    # ═══════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    model_names = results_df["Model"].tolist()
    colors = [MODEL_COLORS.get(n, NAVY) for n in model_names]

    metrics_list = [
        ("R²", results_df["R2"].tolist(), "higher is better"),
        ("RMSE (mm/s)", results_df["RMSE"].tolist(), "lower is better"),
        ("MAPE (%)", results_df["MAPE"].tolist(), "lower is better")
    ]

    for ax, (metric_name, values, note) in zip(axes, metrics_list):
        bars = ax.barh(model_names, values, color=colors, edgecolor="white",
                       height=0.6, zorder=3)

        # Highlight best model
        if "higher" in note:
            best_idx = np.argmax(values)
        else:
            best_idx = np.argmin(values)

        bars[best_idx].set_edgecolor(ORANGE)
        bars[best_idx].set_linewidth(3)

        # Value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + max(values)*0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.2f}', va='center', fontsize=9, fontweight='bold')

        ax.set_xlabel(metric_name)
        ax.set_title(f"{metric_name}\n({note})", color=NAVY, fontsize=12)
        ax.invert_yaxis()

    plt.suptitle("Model Performance Comparison", fontsize=15,
                 fontweight='bold', color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig05_model_comparison.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 5 — Model comparison chart saved")

    # ═══════════════════════════════════════════════════════════════════
    # Fig 6 — Actual vs Predicted (XGBoost + Random Forest)
    # ═══════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, model_name in zip(axes, ["XGBoost", "Random Forest"]):
        y_pred = predictions[model_name]
        metrics = compute_metrics(y_test, y_pred)

        ax.scatter(y_test, y_pred, c=NAVY, s=40, alpha=0.6,
                   edgecolors="white", linewidth=0.4, zorder=3)

        # Perfect prediction line
        lims = [0, max(y_test.max(), y_pred.max()) * 1.1]
        ax.plot(lims, lims, 'r--', lw=1.5, alpha=0.8, label="Perfect Prediction")

        # ±20% error bands
        ax.fill_between(np.linspace(lims[0], lims[1], 100),
                        np.linspace(lims[0], lims[1], 100) * 0.8,
                        np.linspace(lims[0], lims[1], 100) * 1.2,
                        alpha=0.08, color=ORANGE, label="±20% band")

        ax.set_xlabel("Actual PPV (mm/s)")
        ax.set_ylabel("Predicted PPV (mm/s)")
        ax.set_title(f"{model_name}\nR²={metrics['R2']:.4f} | RMSE={metrics['RMSE']:.2f} mm/s",
                     color=NAVY)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')

    plt.suptitle("Actual vs Predicted PPV — Top Models", fontsize=15,
                 fontweight='bold', color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig06_actual_vs_predicted.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print_done("Fig 6 — Actual vs Predicted scatter saved")

    # Print final summary
    print(f"\n  Best Model: {results_df.iloc[0]['Model']} (R² = {results_df.iloc[0]['R2']:.4f})")
    print()


if __name__ == "__main__":
    main()
