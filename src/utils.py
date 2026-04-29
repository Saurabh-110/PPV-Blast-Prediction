"""
Shared Utilities for Blast PPV Prediction Project
==================================================
Provides:
  - Project paths (BASE_DIR, DATA_DIR, MODELS_DIR, FIGURES_DIR, RESULTS_DIR)
  - Color constants (NAVY, ORANGE, DGMS zone colors)
  - Feature lists (FEATURES, TARGETS)
  - Metric computation function (compute_metrics)
  - CMRI predictor function (cmri_ppv)
  - Plot style configuration

Author : Saurabh Kumar (21MI33020)
Project: ML-Based PPV Prediction | IIT Kharagpur Mining Engineering
"""

import os
import sys
import numpy as np
from pathlib import Path

# ─── Project Paths ───────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_DIR = BASE_DIR / "results"

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, FIGURES_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Color Palette ──────────────────────────────────────────────────
NAVY = "#1a3a5c"
NAVY_DARK = "#1F3864"
ORANGE = "#e8722a"
ORANGE_DARK = "#C55A11"
LIGHT_BLUE = "#d6e6f5"
WHITE = "#ffffff"

# DGMS safety zone colors
ZONE_SAFE = "#27500A"       # dark green  — PPV ≤ 5 mm/s
ZONE_CAUTION = "#BA7517"    # amber       — 5 < PPV ≤ 10 mm/s
ZONE_WARNING = "#E24B4A"    # red         — 10 < PPV ≤ 25 mm/s
ZONE_DANGER = "#791F1F"     # dark red    — PPV > 25 mm/s

# Model colors for plots
MODEL_COLORS = {
    "Linear Regression": "#6c757d",
    "SVR": "#17a2b8",
    "Random Forest": "#28a745",
    "XGBoost": "#e8722a",
    "ANN (MLP)": "#6f42c1"
}

# ─── Feature & Target Lists ─────────────────────────────────────────
FEATURES = [
    "Maximum_Charge_Per_Delay_kg",
    "Distance_m",
    "Burden_m",
    "Spacing_m",
    "Hole_Depth_m",
    "Number_of_Holes",
    "Stemming_Length_m",
    "Rock_Density_gcc",
    "Scaled_Distance"
]

TARGET_PPV = "PPV_mm_per_s"
TARGET_FREQ = "Dominant_Frequency_Hz"
TARGET_DUR = "Duration_ms"
ALL_TARGETS = [TARGET_PPV, TARGET_FREQ, TARGET_DUR]

# ─── CMRI Constants ─────────────────────────────────────────────────
CMRI_K = 1142       # Site constant (Pal Roy, 1993)
CMRI_ALPHA = 1.562  # Attenuation exponent

# DGMS Limits (mm/s) per structure type
DGMS_LIMITS = {
    "Residential (Kutcha)": 5.0,
    "Industrial / RCC": 10.0,
    "Heritage / Sensitive": 2.0
}

# ─── Metric Computation ─────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    """
    Compute regression metrics: R², RMSE, MAE, MAPE.
    
    Parameters
    ----------
    y_true : array-like — actual values (original scale)
    y_pred : array-like — predicted values (original scale)
    
    Returns
    -------
    dict with keys: R2, RMSE, MAE, MAPE
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    # MAPE: avoid division by zero
    mask = y_true > 0.1
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"R2": round(r2, 4), "RMSE": round(rmse, 4),
            "MAE": round(mae, 4), "MAPE": round(mape, 2)}


def cmri_ppv(distance, charge, K=CMRI_K, alpha=CMRI_ALPHA):
    """
    CMRI empirical predictor for PPV.
    PPV = K × (D / √Q)^(-α)
    
    Parameters
    ----------
    distance : float or array — distance in metres
    charge   : float or array — max charge per delay in kg
    K        : float — site constant (default 1142)
    alpha    : float — attenuation exponent (default 1.562)
    
    Returns
    -------
    PPV in mm/s
    """
    sd = np.array(distance) / np.sqrt(np.array(charge))
    return K * np.power(sd, -alpha)


# ─── Plot Style Configuration ───────────────────────────────────────
def setup_plot_style():
    """Apply consistent matplotlib style for all thesis figures."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.titleweight': 'bold',
        'axes.labelsize': 12,
        'axes.titlecolor': NAVY,
        'axes.labelcolor': NAVY,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--'
    })


def print_header(title):
    """Print a formatted section header to console."""
    width = 70
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def print_done(msg="Done."):
    """Print completion message."""
    print(f"  ✓ {msg}")
