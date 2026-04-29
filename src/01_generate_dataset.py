"""
01 — Generate Blast Vibration Dataset
======================================
Generates a realistic dataset of 280 blast records representing Indian
open-cast coal mine operations (BCCL / ECL / WCL coalfields).

PPV is computed using the CMRI empirical predictor (Pal Roy, 1993) with
physical corrections for burden, stemming, rock density, hole depth,
and number of holes, plus stochastic noise.

Two additional targets are generated:
  - Dominant Frequency (Hz) — important for DGMS IS:6922 compliance
  - Duration (ms) — blast vibration event duration

Inputs : None (self-contained with numpy seed 42)
Outputs: data/blast_vibration_dataset.csv (280 rows × 12 columns)

Run: python src/01_generate_dataset.py
"""

import sys
import os
# Resolve project root robustly (works from VS Code, terminal, or run_all.py)
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import numpy as np
import pandas as pd
from src.utils import (DATA_DIR, CMRI_K, CMRI_ALPHA, FEATURES,
                        ALL_TARGETS, print_header, print_done)


def generate_dataset(n_samples=280, seed=42):
    """
    Generate synthetic blast vibration dataset.
    
    Parameters
    ----------
    n_samples : int — number of blast records to generate
    seed      : int — random seed for reproducibility
    
    Returns
    -------
    pd.DataFrame with 9 input features + 3 target variables
    """
    print_header("STEP 1: Generating Blast Vibration Dataset")
    print(f"  Samples: {n_samples} | Seed: {seed}")
    print(f"  CMRI Constants: K={CMRI_K}, α={CMRI_ALPHA}")

    rng = np.random.RandomState(seed)

    # ── Generate Input Features ──────────────────────────────────────
    Q = rng.uniform(50, 600, n_samples)             # Max charge per delay (kg)
    D = rng.uniform(50, 1500, n_samples)             # Distance (m)
    burden = rng.uniform(2.5, 5.0, n_samples)        # Burden (m)
    spacing = rng.uniform(3.0, 6.5, n_samples)       # Spacing (m)
    hole_depth = rng.uniform(4.0, 12.0, n_samples)   # Hole depth (m)
    n_holes = rng.randint(1, 9, n_samples)            # Number of holes (1-8)
    stemming = rng.uniform(1.5, 4.5, n_samples)      # Stemming length (m)
    rock_density = rng.uniform(1.80, 2.80, n_samples) # Rock density (g/cc)
    SD = D / np.sqrt(Q)                               # Scaled distance

    print("  ✓ Input features generated")

    # ── Compute PPV (CMRI + Physical Corrections + Noise) ────────────
    # Base CMRI predictor: PPV = K × (D/√Q)^(-α)
    ppv_base = CMRI_K * np.power(SD, -CMRI_ALPHA)

    # Physical corrections
    corr_burden   = 1 + 0.08 * (burden / 3.5)
    corr_holes    = 1 + 0.05 * (n_holes / 4.0)
    corr_stemming = 1 - 0.04 * (stemming / 3.0)
    corr_density  = 1 + 0.06 * (rock_density - 2.3)
    corr_depth    = 1 + 0.03 * ((hole_depth - 8.0) / 4.0)

    ppv_corrected = ppv_base * corr_burden * corr_holes * corr_stemming * corr_density * corr_depth

    # Stochastic noise (Normal distribution, mean=1.0, std=0.12)
    noise_ppv = rng.normal(1.0, 0.12, n_samples)
    ppv = ppv_corrected * noise_ppv

    # Clip to physical range
    ppv = np.clip(ppv, 0.5, 180.0)
    print("  ✓ PPV computed (CMRI + corrections + noise)")

    # ── Compute Dominant Frequency ───────────────────────────────────
    # f = 15 × (SD/50)^0.45 × (ρ/2.3)^0.3 × (H/8)^(-0.2) × noise
    freq = (15 * np.power(SD / 50, 0.45)
            * np.power(rock_density / 2.3, 0.3)
            * np.power(hole_depth / 8, -0.2)
            * rng.normal(1.0, 0.08, n_samples))
    freq = np.clip(freq, 2, 55)
    print("  ✓ Dominant frequency computed")

    # ── Compute Duration ─────────────────────────────────────────────
    # d = 0.8 × Q^0.4 × (1 + 0.015×D) × noise
    duration = (0.8 * np.power(Q, 0.4)
                * (1 + 0.015 * D)
                * rng.normal(1.0, 0.10, n_samples))
    duration = np.clip(duration, 50, 800)
    print("  ✓ Duration computed")

    # ── Assemble DataFrame ───────────────────────────────────────────
    df = pd.DataFrame({
        "Maximum_Charge_Per_Delay_kg": np.round(Q, 1),
        "Distance_m": np.round(D, 1),
        "Burden_m": np.round(burden, 2),
        "Spacing_m": np.round(spacing, 2),
        "Hole_Depth_m": np.round(hole_depth, 2),
        "Number_of_Holes": n_holes,
        "Stemming_Length_m": np.round(stemming, 2),
        "Rock_Density_gcc": np.round(rock_density, 3),
        "Scaled_Distance": np.round(SD, 2),
        "PPV_mm_per_s": np.round(ppv, 3),
        "Dominant_Frequency_Hz": np.round(freq, 2),
        "Duration_ms": np.round(duration, 1)
    })

    return df


def main():
    df = generate_dataset()

    # Save to CSV
    csv_path = DATA_DIR / "blast_vibration_dataset.csv"
    df.to_csv(csv_path, index=False)
    print_done(f"Dataset saved to {csv_path}")

    # Print summary statistics
    print(f"\n  Shape: {df.shape}")
    print(f"  PPV range: {df['PPV_mm_per_s'].min():.2f} – {df['PPV_mm_per_s'].max():.2f} mm/s")
    print(f"  PPV mean:  {df['PPV_mm_per_s'].mean():.2f} mm/s")
    print(f"  PPV median:{df['PPV_mm_per_s'].median():.2f} mm/s")
    print(f"  Frequency range: {df['Dominant_Frequency_Hz'].min():.1f} – {df['Dominant_Frequency_Hz'].max():.1f} Hz")
    print(f"  Duration range:  {df['Duration_ms'].min():.0f} – {df['Duration_ms'].max():.0f} ms")
    print(f"  Scaled Distance: {df['Scaled_Distance'].min():.1f} – {df['Scaled_Distance'].max():.1f}")
    print()


if __name__ == "__main__":
    main()
