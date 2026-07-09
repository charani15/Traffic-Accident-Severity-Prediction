# ==============================================================
# generate_dataset.py
# Generates a realistic synthetic accident_data.csv
# Run this ONCE from the dataset/ folder:  python generate_dataset.py
# ==============================================================

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 2000   # number of rows — change freely

# ── Categorical pools ──────────────────────────────────────
vehicles = ['Car', 'Bike', 'Truck']
weathers  = ['Clear', 'Rainy', 'Foggy']
times     = ['Day', 'Night']

# ── Random base features ───────────────────────────────────
vehicle = np.random.choice(vehicles, N, p=[0.60, 0.25, 0.15])
weather  = np.random.choice(weathers,  N, p=[0.55, 0.30, 0.15])
time     = np.random.choice(times,     N, p=[0.65, 0.35])
speed    = np.round(np.random.normal(60, 25, N).clip(5, 200), 1)
temp     = np.round(np.random.normal(28, 8,  N).clip(-5, 50), 1)

# ── Rule-based severity label (realistic logic) ────────────
# A severity score is built from multiple risk factors,
# then bucketed into Low / Medium / High.
severity_score = np.zeros(N)

# Speed risk
severity_score += np.where(speed > 100, 2,
                  np.where(speed >  60, 1, 0))

# Vehicle risk
severity_score += np.where(vehicle == 'Truck', 2,
                  np.where(vehicle == 'Bike',  1, 0))

# Weather risk
severity_score += np.where(weather == 'Foggy', 2,
                  np.where(weather == 'Rainy', 1, 0))

# Night driving adds risk
severity_score += np.where(time == 'Night', 1, 0)

# Extreme temp adds minor risk
severity_score += np.where((temp > 42) | (temp < 5), 1, 0)

# Add noise to make labels non-deterministic (realistic)
severity_score += np.random.uniform(-0.8, 0.8, N)

# Bucket into 3 classes
severity = np.where(severity_score >= 4, 'High',
           np.where(severity_score >= 2, 'Medium', 'Low'))

# ── Assemble DataFrame ────────────────────────────────────
df = pd.DataFrame({
    'speed':    speed,
    'temp':     temp,
    'vehicle':  vehicle,
    'weather':  weather,
    'time':     time,
    'severity': severity
})

# ── Save ──────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(__file__), 'accident_data.csv')
df.to_csv(out_path, index=False)

# ── Summary ───────────────────────────────────────────────
print(f"✅ Dataset saved to: {out_path}")
print(f"   Rows  : {len(df)}")
print(f"   Columns: {list(df.columns)}")
print("\nSeverity distribution:")
print(df['severity'].value_counts())
print("\nFirst 5 rows:")
print(df.head())
