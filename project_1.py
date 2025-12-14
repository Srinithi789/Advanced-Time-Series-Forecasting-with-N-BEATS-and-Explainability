"""
Advanced Time Series Forecasting with N-BEATS and Explainability

Author: Avinash

Framework: PyTorch
Dataset: Electricity Consumption (Univariate)
"""

from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ---------------------------------------------------------------------
# Dataset Utilities
# ---------------------------------------------------------------------

class TimeSeriesDataset(Dataset):
    """
    Sliding window dataset for univariate time series forecasting.

    Args:
        series (np.ndarray): Scaled time series data
        lookback (int): Number of past timesteps
        horizon (int): Forecast horizon
    """

    def __init__(self, series: np.ndarray, lookback: int, horizon: int):
        self.series = series
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.series) - self.lookback - self.horizon

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.series[idx: idx + self.lookback]
        y = self.series[idx + self.lookback: idx + self.lookback + self.horizon]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ---------------------------------------------------------------------
# N-BEATS Model Components
# ---------------------------------------------------------------------

class NBeatsBlock(nn.Module):
    """
    Base N-BEATS block.

    Args:
        input_size (int)
        theta_size (int)
        basis (str): 'trend' or 'seasonality'
    """

    def __init__(self, input_size: int, theta_size: int, basis: str):
        super().__init__()
        self.basis = basis

        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, theta_size)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        theta = self.fc(x)

        if self.basis == "trend":
            backcast = theta[:, :-1]
            forecast = theta[:, -1:].repeat(1, 1)
        else:
            backcast = theta[:, :-1]
            forecast = theta[:, -1:].repeat(1, 1)

        return backcast, forecast


class NBeats(nn.Module):
    """
    N-BEATS architecture with trend and seasonality stacks.
    """

    def __init__(self, lookback: int, horizon: int):
        super().__init__()

        self.trend_block = NBeatsBlock(
            input_size=lookback,
            theta_size=lookback + horizon,
            basis="trend"
        )

        self.seasonal_block = NBeatsBlock(
            input_size=lookback,
            theta_size=lookback + horizon,
            basis="seasonality"
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        residual = x

        trend_back, trend_fore = self.trend_block(residual)
        residual = residual - trend_back

        seas_back, seas_fore = self.seasonal_block(residual)

        forecast = trend_fore + seas_fore

        return {
            "forecast": forecast,
            "trend": trend_fore,
            "seasonality": seas_fore
        }


# ---------------------------------------------------------------------
# Training Utilities
# ---------------------------------------------------------------------

def train_model(
    model: nn.Module,
    dataloader: DataLoader,
    epochs: int = 20,
    lr: float = 1e-3
) -> None:
    """
    Train N-BEATS model.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in dataloader:
            optimizer.zero_grad()
            output = model(x)["forecast"]
            loss = loss_fn(output, y[:, :1])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader
) -> Tuple[float, float]:
    """
    Evaluate model using RMSE and MAE.
    """
    preds, trues = [], []

    model.eval()
    with torch.no_grad():
        for x, y in dataloader:
            out = model(x)["forecast"]
            preds.append(out.numpy())
            trues.append(y[:, :1].numpy())

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    rmse = np.sqrt(mean_squared_error(trues, preds))
    mae = mean_absolute_error(trues, preds)

    return rmse, mae


# ---------------------------------------------------------------------
# Baseline Model
# ---------------------------------------------------------------------

def exponential_smoothing_baseline(
    train: np.ndarray,
    test: np.ndarray
) -> Tuple[float, float]:
    """
    Exponential Smoothing baseline.
    """
    model = ExponentialSmoothing(train, trend="add", seasonal=None)
    fitted = model.fit()
    preds = fitted.forecast(len(test))

    rmse = np.sqrt(mean_squared_error(test, preds))
    mae = mean_absolute_error(test, preds)

    return rmse, mae


# ---------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------

def main() -> None:
    """
    Main project pipeline.
    """

    # ---------------- Dataset ----------------
    series = pd.read_csv(
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
    )["Passengers"].values

    scaler = StandardScaler()
    series_scaled = scaler.fit_transform(series.reshape(-1, 1)).flatten()

    # ---------------- Splits ----------------
    train_size = int(0.7 * len(series_scaled))
    val_size = int(0.15 * len(series_scaled))

    train = series_scaled[:train_size]
    val = series_scaled[train_size:train_size + val_size]
    test = series_scaled[train_size + val_size:]

    # ---------------- Hyperparameters ----------------
    LOOKBACK = 24
    HORIZON = 1
    BATCH_SIZE = 32

    train_ds = TimeSeriesDataset(train, LOOKBACK, HORIZON)
    test_ds = TimeSeriesDataset(test, LOOKBACK, HORIZON)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # ---------------- Model ----------------
    model = NBeats(LOOKBACK, HORIZON)
    train_model(model, train_loader)

    # ---------------- Evaluation ----------------
    nbeats_rmse, nbeats_mae = evaluate_model(model, test_loader)

    baseline_rmse, baseline_mae = exponential_smoothing_baseline(
        train, test[:len(test) - LOOKBACK]
    )

    print("\nPerformance Comparison")
    print(f"N-BEATS RMSE: {nbeats_rmse:.4f}, MAE: {nbeats_mae:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}, MAE: {baseline_mae:.4f}")

    # ---------------- Interpretability ----------------
    sample_x, _ = test_ds[0]
    components = model(sample_x.unsqueeze(0))

    print("\nExtracted Components (Textual Visualization)")
    print("Trend Component:", components["trend"].numpy().flatten())
    print("Seasonality Component:", components["seasonality"].numpy().flatten())


if __name__ == "__main__":
    main()
