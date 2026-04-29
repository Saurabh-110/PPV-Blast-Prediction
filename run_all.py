"""
Master Pipeline Runner — Blast PPV Prediction Project
=======================================================
Executes the complete ML pipeline in sequence:

  Step 1: Generate dataset  (280 blast records)
  Step 2: Exploratory Data Analysis  (Figs 1-4)
  Step 3: Train ML models  (5 single-output + 1 multi-output)
  Step 4: Evaluate models  (Figs 5-6, metrics CSV)
  Step 5: Feature importance & residuals  (Figs 7-8)
  Step 6: Safety zone analysis  (Fig 9, safe distances)
  Step 7: SHAP explainability  (Figs 10-12)
  Step 8: Multi-output prediction  (Figs 13-15)

Run: python run_all.py
"""

import time
import sys
import os

# Ensure the project root is in the path and CWD is correct
_PROJECT_ROOT = os.path.abspath(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)


def main():
    start = time.time()
    banner = """
╔═══════════════════════════════════════════════════════════════════════╗
║     BLAST PPV PREDICTION — COMPLETE ML PIPELINE                     ║
║     M.Tech Thesis | Saurabh Kumar | IIT Kharagpur                   ║
║     Dept. of Mining Engineering | Prof. D. Chakravarty              ║
╚═══════════════════════════════════════════════════════════════════════╝
    """
    print(banner)

    steps = [
        ("src.01_generate_dataset", "Dataset Generation"),
        ("src.02_eda", "Exploratory Data Analysis"),
        ("src.03_train_models", "Model Training"),
        ("src.04_evaluate_models", "Model Evaluation"),
        ("src.05_feature_importance", "Feature Importance & Residuals"),
        ("src.06_safety_zone_analysis", "Safety Zone Analysis"),
        ("src.07_shap_analysis", "SHAP Explainability"),
        ("src.08_multioutput_prediction", "Multi-Output Prediction"),
    ]

    for i, (module, desc) in enumerate(steps, 1):
        print(f"\n{'▸'*3} Running Step {i}/8: {desc} {'▸'*3}")
        t0 = time.time()

        try:
            mod = __import__(module, fromlist=["main"])
            mod.main()
            elapsed = time.time() - t0
            print(f"  ⏱ Step {i} completed in {elapsed:.1f}s")
        except Exception as e:
            print(f"  ✗ ERROR in Step {i}: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    total = time.time() - start
    print(f"""
╔═══════════════════════════════════════════════════════════════════════╗
║  PIPELINE COMPLETE — All 8 steps finished in {total:.1f}s              
║                                                                       
║  Outputs:                                                             
║    data/blast_vibration_dataset.csv    (280 rows × 12 cols)           
║    models/*.pkl                        (6 models + scaler)            
║    figures/fig01-fig15.png             (15 publication figures)        
║    results/*.csv                       (metrics, predictions, SHAP)   
║                                                                       
║  Next: streamlit run app.py                                           
╚═══════════════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()
