"""Forecasting models shared by the time-series pages, CV and the Leaderboard.

Every `*_forecast` function takes a training series (oldest first) and a horizon and
returns a numpy array with `steps` predictions. Heavy libraries (Prophet,
TensorFlow) are imported inside the functions that need them, so importing this
module doesn't load them on every page.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from pages.utils.nfl_schedule import DRAFT_DATES, SB_DATES, get_detailed_season_flags

# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

BASELINE_MODELS = [
    "Naive",
    "Seasonal Naive",
    "Mean",
    "Recent Mean",
    "Trend Naive (Drift)",
    "Trend Seasonal",
]


def baseline_forecast(train, steps, model, m=52, k=10, trend_type="Additive"):
    """Forecast with one of the simple baselines in `BASELINE_MODELS`."""
    train = np.asarray(train, dtype=float)
    last_val, first_val, n_train = train[-1], train[0], len(train)
    h_vals = np.arange(1, steps + 1)

    def seasonal_pattern():
        reps = int(np.ceil(steps / m))
        return np.tile(train[-m:], reps)[:steps]

    if model == "Naive":
        return np.repeat(last_val, steps)
    if model == "Seasonal Naive":
        return seasonal_pattern()
    if model == "Mean":
        return np.repeat(train.mean(), steps)
    if model == "Recent Mean":
        return np.repeat(train[-k:].mean(), steps)

    # Slope between the first and the last observation
    drift = (last_val - first_val) / (n_train - 1)
    if model == "Trend Naive (Drift)":
        return last_val + h_vals * drift
    if model == "Trend Seasonal":
        if trend_type == "Additive":
            return seasonal_pattern() + h_vals * drift
        # Multiplicative: scale by compound growth (floor avoids division by ~0)
        growth_rate = (max(0.1, last_val) / max(0.1, first_val)) ** (1 / (n_train - 1))
        return seasonal_pattern() * growth_rate**h_vals
    msg = f"Unknown baseline: {model}"
    raise ValueError(msg)


# --------------------------------------------------------------------------
# Exponential smoothing
# --------------------------------------------------------------------------

# Display name -> (trend, seasonal)
ETS_MODELS = {
    "Simple (SES)": (None, None),
    "Holt (trend)": ("add", None),
    "Holt-Winters (trend + season)": ("add", "add"),
}


def fit_ets(
    train,
    trend=None,
    seasonal=None,
    m=52,
    *,
    damped=False,
    alpha=None,
    beta=None,
    gamma=None,
):
    """Fit exponential smoothing; smoothing weights left as None are optimised."""
    model = ExponentialSmoothing(
        np.asarray(train, dtype=float),
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=m if seasonal else None,
        damped_trend=bool(damped and trend),
        initialization_method="estimated",
    )
    fixed = {
        "smoothing_level": alpha,
        "smoothing_trend": beta if trend else None,
        "smoothing_seasonal": gamma if seasonal else None,
    }
    return model.fit(**{k: v for k, v in fixed.items() if v is not None})


def ets_forecast(train, steps, trend="add", seasonal="add", m=52):
    return np.asarray(fit_ets(train, trend, seasonal, m).forecast(steps))


# --------------------------------------------------------------------------
# SARIMA
# --------------------------------------------------------------------------


def fit_sarima(train, order, seasonal_order=(0, 0, 0, 0), *, enforce=False):
    """Fit SARIMAX without storing per-step state matrices.

    `low_memory=True` cuts a weekly s=52 fit from ~600-800 MB to a few MB while
    still providing forecasts, AIC, residuals and the summary. `enforce` restricts
    the parameters to stationary/invertible values (slower, sometimes fails).
    """
    model = SARIMAX(
        np.asarray(train, dtype=float),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=enforce,
        enforce_invertibility=enforce,
    )
    return model.fit(disp=False, low_memory=True)


def sarima_forecast(train, steps, order=(1, 0, 0), seasonal_order=(0, 1, 1, 52)):
    return np.asarray(fit_sarima(train, order, seasonal_order).forecast(steps))


# --------------------------------------------------------------------------
# Machine learning (regression on lag / calendar features)
# --------------------------------------------------------------------------

ML_MODELS = ["Linear Regression", "Random Forest", "Gradient Boosting"]


def make_ml_model(name, seed=42):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        )
    return GradientBoostingRegressor(random_state=seed)


def build_features(dates, y, lags=(1, 2, 52), rolling=(4,), calendar=True, nfl=True):
    """Feature table for every position of `y`.

    Lag and rolling features only use values *before* each row (no peeking at the
    target). Calendar and NFL-phase features are known in advance, so they are
    also available for future dates.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float))
    feats = pd.DataFrame(index=y.index)
    for lag in lags:
        feats[f"lag_{lag}"] = y.shift(lag)
    for window in rolling:
        feats[f"rolling_mean_{window}"] = y.shift(1).rolling(window).mean()
    if calendar:
        feats["month"] = dates.dt.month
        feats["week_of_year"] = dates.dt.isocalendar().week.astype(int).to_numpy()
    if nfl:
        is_pre, is_reg, is_post = get_detailed_season_flags(dates)
        feats["is_preseason"] = is_pre.astype(int)
        feats["is_regular_season"] = is_reg.astype(int)
        feats["is_postseason"] = is_post.astype(int)
    return feats


def fit_ml(model_name, dates, y, **feature_cfg):
    """Fit a regressor on all rows whose lag/rolling features are complete."""
    feats = build_features(dates, y, **feature_cfg)
    mask = feats.notna().all(axis=1).to_numpy()
    model = make_ml_model(model_name)
    model.fit(feats[mask], np.asarray(y, dtype=float)[mask])
    return model, list(feats.columns)


def ml_recursive_forecast(model, dates, y, future_dates, **feature_cfg):
    """Predict one step at a time, feeding each prediction back in as a lag."""
    all_dates = pd.concat(
        [pd.Series(pd.to_datetime(dates)), pd.Series(pd.to_datetime(future_dates))],
        ignore_index=True,
    )
    history = list(np.asarray(y, dtype=float))
    n_hist, preds = len(history), []
    for step in range(len(future_dates)):
        pos = n_hist + step
        # Placeholder for the unknown target; features never read row `pos` itself
        feats = build_features(all_dates[: pos + 1], [*history, np.nan], **feature_cfg)
        pred = float(model.predict(feats.iloc[[pos]])[0])
        preds.append(pred)
        history.append(pred)
    return np.array(preds)


def ml_forecast(model_name, dates, y, future_dates, **feature_cfg):
    model, _ = fit_ml(model_name, dates, y, **feature_cfg)
    return ml_recursive_forecast(model, dates, y, future_dates, **feature_cfg)


# --------------------------------------------------------------------------
# Prophet
# --------------------------------------------------------------------------


def _week_ending(dates):
    """Map dates to the Sunday that labels their week in weekly ('W') data."""
    return pd.to_datetime(dates).to_period("W-SUN").end_time.normalize()


def nfl_events_frame(weekly=True):
    """Super Bowl and Draft dates as a Prophet `holidays` frame."""
    sb, draft = pd.to_datetime(SB_DATES), pd.to_datetime(DRAFT_DATES)
    if weekly:
        sb, draft = _week_ending(sb), _week_ending(draft)
    return pd.concat(
        [
            pd.DataFrame({"holiday": "super_bowl", "ds": sb}),
            pd.DataFrame({"holiday": "nfl_draft", "ds": draft}),
        ],
        ignore_index=True,
    )


def prophet_forecast(dates, y, future_dates, *, nfl_events=True, weekly=True):
    from prophet import Prophet  # noqa: PLC0415 (heavy import, only when used)

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=not weekly,
        daily_seasonality=False,
        holidays=nfl_events_frame(weekly) if nfl_events else None,
    )
    model.fit(pd.DataFrame({"ds": pd.to_datetime(dates), "y": y}))
    forecast = model.predict(pd.DataFrame({"ds": pd.to_datetime(future_dates)}))
    return forecast["yhat"].to_numpy()


# --------------------------------------------------------------------------
# LSTM (TensorFlow is imported lazily)
# --------------------------------------------------------------------------


def make_windows(series, window):
    """Turn a 1-D series into (samples, window, 1) inputs and next-value targets."""
    series = np.asarray(series, dtype=np.float32)
    idx = np.arange(window)[None, :] + np.arange(len(series) - window)[:, None]
    return series[idx][..., None], series[window:]


def build_lstm(window, units=16, lr=0.01, seed=42):
    import tensorflow as tf  # noqa: PLC0415 (heavy import, only when used)

    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(window, 1)),
            tf.keras.layers.LSTM(units),
            tf.keras.layers.Dense(1),
        ],
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


def lstm_recursive_forecast(model, last_window, steps):
    """Roll the model forward, appending each prediction to the input window."""
    window = list(np.asarray(last_window, dtype=np.float32))
    preds = []
    for _ in range(steps):
        x = np.array(window[-len(last_window) :], dtype=np.float32)[None, :, None]
        pred = float(np.asarray(model(x, training=False))[0, 0])
        preds.append(pred)
        window.append(pred)
    return np.array(preds)


class MinMaxScaler1D:
    """Scale a series to [0, 1] using the training range only (no leakage)."""

    def __init__(self, train):
        self.lo, self.hi = float(np.min(train)), float(np.max(train))

    def transform(self, x):
        return (np.asarray(x, dtype=np.float32) - self.lo) / (self.hi - self.lo)

    def inverse(self, x):
        return np.asarray(x) * (self.hi - self.lo) + self.lo


def lstm_forecast(train, steps, window=52, units=16, epochs=30, lr=0.01):
    """One-shot LSTM fit + forecast (used by the Leaderboard)."""
    import gc  # noqa: PLC0415

    scaler = MinMaxScaler1D(train)
    scaled = scaler.transform(train)
    x, y = make_windows(scaled, window)
    model = build_lstm(window, units, lr)
    model.fit(x, y, epochs=epochs, batch_size=32, verbose=0)
    preds = lstm_recursive_forecast(model, scaled[-window:], steps)
    # No clear_session(): it resets global Keras state shared by all sessions
    del model
    gc.collect()
    return scaler.inverse(preds)
