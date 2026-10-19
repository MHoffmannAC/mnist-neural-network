"""Data loading and evaluation helpers shared by the time-series pages."""

import numpy as np
import pandas as pd
import streamlit as st

TRENDS_PATH = "./data/NFL_daily_trends.csv"

# Resolution label -> pandas resample rule / number of steps in one year
FREQ_MAP = {"Daily": "D", "Weekly": "W", "Monthly": "ME", "Yearly": "YE"}
PERIOD_MAP = {"Daily": 365, "Weekly": 52, "Monthly": 12, "Yearly": 1}
UNIT_MAP = {"Daily": "days", "Weekly": "weeks", "Monthly": "months", "Yearly": "years"}


# One shared cache entry for every page (instead of one copy per page).
@st.cache_data(max_entries=1, show_spinner=False)
def load_nfl_trends() -> pd.DataFrame:
    """Daily Google search interest for "NFL" with columns `ds` and `y`."""
    df = pd.read_csv(TRENDS_PATH)
    df["ds"] = pd.to_datetime(df["ds"])
    return df.sort_values("ds").reset_index(drop=True)


def resample_trends(df: pd.DataFrame, resolution: str) -> pd.DataFrame:
    """Average the daily series to the given resolution label (e.g. "Weekly")."""
    return df.set_index("ds").resample(FREQ_MAP[resolution]).mean().reset_index()


def forecast_metrics(actual, predicted) -> dict[str, float]:
    """MAE, RMSE and MAPE (in %) of a forecast."""
    actual = np.asarray(actual, dtype=float)
    errors = actual - np.asarray(predicted, dtype=float)
    # Avoid division by zero for MAPE
    actual_safe = np.where(actual == 0, 1e-5, actual)
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "MAPE": float(np.mean(np.abs(errors / actual_safe)) * 100),
    }
