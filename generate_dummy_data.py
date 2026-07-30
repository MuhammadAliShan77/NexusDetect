"""
generate_dummy_data.py
======================
Script to generate synthetic credit card transaction data with class imbalance
(95% normal transactions, 5% fraudulent transactions) for MLOps pipeline testing.
"""

import os
import sys
import numpy as np
import pandas as pd

# Ensure UTF-8 output encoding for Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def generate_fraud_dataset(n_samples: int = 10000, random_seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic financial dataset with realistic behavioral features
    and an imbalanced target class (is_fraud).

    Parameters:
        n_samples (int): Total number of transaction rows to generate.
        random_seed (int): Seed for reproducibility.

    Returns:
        pd.DataFrame: DataFrame containing generated features and target labels.
    """
    np.random.seed(random_seed)
    
    # Calculate counts for imbalanced classes (95% normal, 5% fraud)
    n_fraud = int(n_samples * 0.05)
    n_normal = n_samples - n_fraud

    print(f"Generating dataset with {n_samples} total transactions...")
    print(f" -> Normal (Class 0): {n_normal} (95%)")
    print(f" -> Fraud (Class 1): {n_fraud} (5%)")

    # --- 1. Normal Transactions (Class 0) ---
    amount_normal = np.random.exponential(scale=65.0, size=n_normal) + 5.0
    dist_normal = np.random.exponential(scale=15.0, size=n_normal) + 0.5
    time_normal = np.random.uniform(6.0, 22.0, size=n_normal) # Normal hours 6 AM - 10 PM
    age_normal = np.random.randint(18, 75, size=n_normal)
    device_trust_normal = np.random.beta(a=8, b=2, size=n_normal) # Mostly trusted (0.7 - 1.0)
    velocity_normal = np.random.poisson(lam=2.5, size=n_normal) + 1 # 1 - 5 transactions/day

    # --- 2. Fraudulent Transactions (Class 1) ---
    # Fraudsters tend to make larger purchases, from far locations, unusual hours, untrusted devices
    amount_fraud = np.random.gamma(shape=3.0, scale=250.0, size=n_fraud) + 50.0
    dist_fraud = np.random.gamma(shape=2.5, scale=120.0, size=n_fraud) + 20.0
    time_fraud = np.random.uniform(0.0, 24.0, size=n_fraud) # Anytime, often late night
    age_fraud = np.random.randint(18, 70, size=n_fraud)
    device_trust_fraud = np.random.beta(a=2, b=6, size=n_fraud) # Mostly untrusted (0.0 - 0.4)
    velocity_fraud = np.random.poisson(lam=8.0, size=n_fraud) + 2 # High velocity (burst behavior)

    # --- 3. Assemble Data Frames ---
    df_normal = pd.DataFrame({
        'amount': np.round(amount_normal, 2),
        'location_distance': np.round(dist_normal, 2),
        'time_of_day': np.round(time_normal, 2),
        'user_age': age_normal,
        'device_trust_score': np.round(device_trust_normal, 3),
        'transaction_velocity': velocity_normal,
        'is_fraud': 0
    })

    df_fraud = pd.DataFrame({
        'amount': np.round(amount_fraud, 2),
        'location_distance': np.round(dist_fraud, 2),
        'time_of_day': np.round(time_fraud, 2),
        'user_age': age_fraud,
        'device_trust_score': np.round(device_trust_fraud, 3),
        'transaction_velocity': velocity_fraud,
        'is_fraud': 1
    })

    # Combine & Shuffle
    df_combined = pd.concat([df_normal, df_fraud], ignore_index=True)
    df_shuffled = df_combined.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    return df_shuffled


if __name__ == "__main__":
    output_dir = os.path.join("data", "raw")
    os.makedirs(output_dir, exist_ok=True)
    
    file_path = os.path.join(output_dir, "fraud_data.csv")
    
    df = generate_fraud_dataset(n_samples=10000, random_seed=42)
    df.to_csv(file_path, index=False)
    
    print(f"\n✅ Dataset successfully generated and saved to '{file_path}'")
    print("\nDataset Summary Preview:")
    print(df.head(10))
    print("\nClass Breakdown:")
    print(df['is_fraud'].value_counts(normalize=True).map(lambda v: f"{v*100:.2f}%"))
