"""
anomaly_detection.py
--------------------
Module 4 — Cold-Chain Anomaly Detection

Two complementary approaches:
  1. Isolation Forest   — fast, unsupervised, good for rare outliers
  2. Autoencoder (PyTorch) — learns normal temperature patterns,
                             flags anything with high reconstruction error

Outputs:
    data/models/anomaly_isoforest.pkl
    data/models/anomaly_autoencoder.pt
    data/models/anomaly_scaler.pkl
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR   = Path(__file__).parent.parent.parent / "data"
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "temperature_c", "temp_rolling_mean", "temp_rolling_std",
    "deviation", "normalized_dev",
]


# ── Autoencoder ───────────────────────────────────────────────────────────────
class TempAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            recon = self.forward(x)
            return ((x - recon) ** 2).mean(dim=1)


# ── Training ──────────────────────────────────────────────────────────────────
def load_features() -> pd.DataFrame:
    path = DATA_DIR / "features_anomaly.csv"
    if not path.exists():
        raise FileNotFoundError("features_anomaly.csv not found. Run preprocess.py first.")
    return pd.read_csv(path)


def train_isolation_forest(X_normal: np.ndarray) -> IsolationForest:
    """Train on normal (non-excursion) readings only."""
    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,   # expected ~5% anomalies in unseen data
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_normal)
    return model


def train_autoencoder(X_normal: np.ndarray, epochs: int = 30, batch_size: int = 512):
    """Train autoencoder on normal readings. High reconstruction error = anomaly."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tensor = torch.FloatTensor(X_normal).to(device)
    dataset  = TensorDataset(X_tensor, X_tensor)
    loader   = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model     = TempAutoencoder(input_dim=X_normal.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    losses = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for X_batch, _ in loader:
            optimizer.zero_grad()
            recon = model(X_batch)
            loss  = criterion(recon, X_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        losses.append(avg)
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1:3d}/{epochs}  loss={avg:.6f}")

    return model, losses


def evaluate(iso_model, ae_model, scaler, X_all, y_true):
    """Evaluate both models on full dataset (including anomalies)."""
    X_scaled = scaler.transform(X_all)

    # Isolation Forest predictions (-1 = anomaly, 1 = normal)
    iso_pred  = iso_model.predict(X_scaled)
    iso_binary = (iso_pred == -1).astype(int)

    # Autoencoder reconstruction error
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tensor = torch.FloatTensor(X_scaled).to(device)
    ae_model.eval()
    recon_err = ae_model.reconstruction_error(X_tensor).cpu().numpy()

    # Threshold = 95th percentile of normal reconstruction errors
    normal_mask   = y_true == 0
    threshold     = np.percentile(recon_err[normal_mask], 95)
    ae_binary     = (recon_err > threshold).astype(int)

    # Ensemble: flag if EITHER model detects anomaly
    ensemble_pred = ((iso_binary + ae_binary) >= 1).astype(int)

    print("\n  Isolation Forest:")
    print(classification_report(y_true, iso_binary, target_names=["normal", "anomaly"], zero_division=0))

    print("  Autoencoder:")
    print(classification_report(y_true, ae_binary, target_names=["normal", "anomaly"], zero_division=0))

    print("  Ensemble (ISO OR AE):")
    print(classification_report(y_true, ensemble_pred, target_names=["normal", "anomaly"], zero_division=0))

    if y_true.sum() > 0:
        print(f"  Ensemble ROC-AUC: {roc_auc_score(y_true, recon_err):.4f}")

    return ae_binary, threshold


def train():
    print("Loading anomaly features...")
    df = load_features().dropna(subset=FEATURES)
    print(f"  Total readings:  {len(df):,}")
    print(f"  Excursion rate:  {df['excursion'].mean():.1%}")

    X_all  = df[FEATURES].values
    y_true = df["excursion"].values

    # Train only on NORMAL readings
    X_normal = X_all[y_true == 0]
    print(f"  Normal readings: {len(X_normal):,}")

    scaler   = StandardScaler()
    X_scaled_normal = scaler.fit_transform(X_normal)
    X_scaled_all    = scaler.transform(X_all)
    joblib.dump(scaler, MODELS_DIR / "anomaly_scaler.pkl")

    # ── Isolation Forest ──────────────────────────────────────────
    print("\nTraining Isolation Forest...")
    iso_model = train_isolation_forest(X_scaled_normal)
    joblib.dump(iso_model, MODELS_DIR / "anomaly_isoforest.pkl")
    print("  ✓ Isolation Forest saved")

    # ── Autoencoder ───────────────────────────────────────────────
    print("\nTraining Autoencoder...")
    ae_model, losses = train_autoencoder(X_scaled_normal, epochs=30)
    torch.save(ae_model.state_dict(), MODELS_DIR / "anomaly_autoencoder.pt")
    print("  ✓ Autoencoder saved")

    # ── Evaluation ────────────────────────────────────────────────
    print("\nEvaluating on full dataset (inc. anomalies)...")
    ae_binary, ae_threshold = evaluate(iso_model, ae_model, scaler, X_all, y_true)

    # Save threshold for inference
    joblib.dump({"ae_threshold": ae_threshold}, MODELS_DIR / "anomaly_threshold.pkl")

    # Training loss plot
    plt.figure(figsize=(7, 4))
    plt.plot(losses, color="#02C39A", linewidth=2)
    plt.title("Autoencoder Training Loss", fontsize=12)
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "anomaly_ae_loss.png", dpi=120)
    plt.close()
    print("  ✓ Training loss plot saved")


def predict_single(reading: dict, iso_model=None, ae_model=None, scaler=None, threshold_info=None):
    """
    Real-time anomaly detection for a single temperature reading.
    Returns anomaly flag + confidence.
    """
    if iso_model is None:
        iso_model = joblib.load(MODELS_DIR / "anomaly_isoforest.pkl")
    if scaler is None:
        scaler = joblib.load(MODELS_DIR / "anomaly_scaler.pkl")
    if threshold_info is None:
        threshold_info = joblib.load(MODELS_DIR / "anomaly_threshold.pkl")

    X = pd.DataFrame([reading])[FEATURES].values
    X_scaled = scaler.transform(X)

    iso_flag = int(iso_model.predict(X_scaled)[0] == -1)

    if ae_model is not None:
        device   = torch.device("cpu")
        X_tensor = torch.FloatTensor(X_scaled)
        ae_model.eval()
        recon_err = ae_model.reconstruction_error(X_tensor).item()
        ae_flag   = int(recon_err > threshold_info["ae_threshold"])
    else:
        ae_flag   = 0
        recon_err = 0.0

    anomaly = int(iso_flag or ae_flag)
    severity = "CRITICAL" if recon_err > threshold_info.get("ae_threshold", 1) * 3 \
               else "WARNING" if anomaly else "NOMINAL"

    return {
        "anomaly_detected":      bool(anomaly),
        "isolation_forest_flag": bool(iso_flag),
        "autoencoder_flag":      bool(ae_flag),
        "reconstruction_error":  round(recon_err, 5),
        "severity":              severity,
    }


if __name__ == "__main__":
    train()
