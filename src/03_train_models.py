"""
03 — Train ML Models for PPV Prediction
=========================================
Trains 5 single-output models and 1 multi-output model:

  1. Linear Regression          — baseline (≡ CMRI approach)
  2. SVR (RBF kernel)           — kernel method
  3. Random Forest              — ensemble tree
  4. XGBoost                    — gradient boosted trees
  5. ANN (MLPRegressor)         — neural network
  6. MultiOutput Random Forest  — 3 targets (PPV, Freq, Duration)

Pre-processing:
  - log1p(PPV) transformation for normalising right-skewed target
  - StandardScaler for LR, SVR, ANN (tree models use raw features)
  - 80/20 train-test split (random_state=42)

Inputs : data/blast_vibration_dataset.csv
Outputs: models/*.pkl (6 model files + scaler + split data)

Run: python src/03_train_models.py
"""

import sys, os
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from src.utils import (DATA_DIR, MODELS_DIR, FEATURES, TARGET_PPV,
                        ALL_TARGETS, print_header, print_done)


def main():
    print_header("STEP 3: Training ML Models")

    # ── Load Data ────────────────────────────────────────────────────
    df = pd.read_csv(DATA_DIR / "blast_vibration_dataset.csv")
    print(f"  Dataset: {df.shape[0]} samples × {df.shape[1]} features")

    X = df[FEATURES].values
    y_ppv = np.log1p(df[TARGET_PPV].values)   # log-transform target
    y_multi = df[ALL_TARGETS].values           # multi-output targets

    # ── Train/Test Split ─────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_ppv, test_size=0.2, random_state=42
    )
    # Multi-output split (same indices)
    X_train_mo, X_test_mo, y_train_mo, y_test_mo = train_test_split(
        X, y_multi, test_size=0.2, random_state=42
    )

    print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ── Feature Scaling ──────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Save scaler and split data
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump({
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "X_train_sc": X_train_sc, "X_test_sc": X_test_sc,
        "X_train_mo": X_train_mo, "X_test_mo": X_test_mo,
        "y_train_mo": y_train_mo, "y_test_mo": y_test_mo,
    }, MODELS_DIR / "train_test_data.pkl")
    print_done("Scaler fitted and data split saved")

    # ── Model Definitions ────────────────────────────────────────────
    models = {
        "Linear Regression": {
            "model": LinearRegression(),
            "scaled": True
        },
        "SVR": {
            "model": SVR(kernel='rbf', C=10, epsilon=0.1),
            "scaled": True
        },
        "Random Forest": {
            "model": RandomForestRegressor(
                n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
            ),
            "scaled": False
        },
        "XGBoost": {
            "model": XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42,
                verbosity=0, n_jobs=-1
            ),
            "scaled": False
        },
        "ANN (MLP)": {
            "model": MLPRegressor(
                hidden_layer_sizes=(128, 64, 32), activation='relu',
                max_iter=1000, random_state=42, early_stopping=True,
                validation_fraction=0.15
            ),
            "scaled": True
        }
    }

    # ── Train Single-Output Models ───────────────────────────────────
    print(f"\n  Training 5 single-output models (target: log1p(PPV))...")
    print(f"  {'─'*55}")

    for name, cfg in models.items():
        Xt = X_train_sc if cfg["scaled"] else X_train
        model = cfg["model"]
        model.fit(Xt, y_train)

        # Save model
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, MODELS_DIR / f"{safe_name}.pkl")

        # Quick train score
        Xte = X_test_sc if cfg["scaled"] else X_test
        score = model.score(Xte, y_test)
        print(f"  {name:25s} → R² (log-space) = {score:.4f}  ✓ saved")

    # ── Train Multi-Output Model ─────────────────────────────────────
    print(f"\n  Training multi-output model (3 targets)...")
    mo_model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        )
    )
    mo_model.fit(X_train_mo, y_train_mo)
    joblib.dump(mo_model, MODELS_DIR / "MultiOutput_RF.pkl")

    mo_score = mo_model.score(X_test_mo, y_test_mo)
    print(f"  MultiOutput RF           → R² (avg) = {mo_score:.4f}  ✓ saved")

    print_done(f"\nAll models saved to {MODELS_DIR}")
    print(f"  Files: {list(MODELS_DIR.glob('*.pkl'))}")
    print()


if __name__ == "__main__":
    main()
