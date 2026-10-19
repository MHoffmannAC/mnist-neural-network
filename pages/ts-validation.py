import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages.utils.ts import (
    FREQ_MAP,
    PERIOD_MAP,
    forecast_metrics,
    load_nfl_trends,
    resample_trends,
)
from pages.utils.ts_models import (
    baseline_forecast,
    ets_forecast,
    ml_forecast,
    sarima_forecast,
)
from pages.utils.ui import apply_base_css, metric_card, page_intro, takeaway, term

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Time-Series CV Playground")

# Custom CSS for the Playground aesthetic
apply_base_css("purple")


df_raw = load_nfl_trends()


def fit_and_forecast(  # noqa: PLR0911, PLR0913
    y_train, horizon, model_choice, yearly_period, dates_train, dates_test,
):
    """One fold's forecast with the chosen model."""
    if model_choice == "SARIMA (1,0,0)x(0,1,1)":
        # Same lean order as the Leaderboard: ~1-2 s per weekly fold
        return sarima_forecast(y_train, horizon, (1, 0, 0), (0, 1, 1, yearly_period))
    if model_choice == "Holt-Winters":
        return ets_forecast(y_train, horizon, "add", "add", yearly_period)
    if model_choice == "Random Forest (ML)":
        return ml_forecast(
            "Random Forest",
            dates_train,
            y_train,
            dates_test,
            lags=(1, 2, yearly_period),
        )
    if model_choice == "Seasonal Naive":
        if len(y_train) < yearly_period:
            return np.repeat(y_train[-1], horizon)
        return baseline_forecast(
            y_train, horizon, "Seasonal Naive", m=yearly_period,
        )
    if model_choice == "Naive":
        return baseline_forecast(y_train, horizon, "Naive")
    return baseline_forecast(y_train, horizon, "Mean")


# --- Per-Fold Forecast (Cached) ---
# Cached per fold so that UI-only interactions (e.g. switching the plotted metric)
# don't refit every model, while the progress bar still reflects new fits.
# Bounded: each entry is only a short forecast array.
@st.cache_data(max_entries=1000, show_spinner=False)
def forecast_fold(
    y_train, horizon, model_choice, yearly_period, dates_train, dates_test,
):
    """Returns (forecast, error). If the model fails, the forecast is Naive."""
    try:
        return fit_and_forecast(
            y_train, horizon, model_choice, yearly_period, dates_train, dates_test,
        ), None
    except Exception as e:  # noqa: BLE001
        return np.repeat(y_train[-1], horizon), f"{type(e).__name__}: {e}"


# Rough per-fold fit times (weekly data), measured locally
SLOW_MODEL_SECONDS = {"SARIMA (1,0,0)x(0,1,1)": 1.3, "Random Forest (ML)": 0.3}


# --- Sidebar Configuration ---
with st.sidebar:
    st.title("⏱️ CV Configuration")

    st.subheader("1. Data Resolution")
    resample_freq = st.selectbox(
        "Resolution",
        ["Daily", "Weekly", "Monthly"],
        index=1,
        help=term("resolution"),
    )
    current_freq = FREQ_MAP[resample_freq]
    yearly_period = PERIOD_MAP[resample_freq]

    # Pre-calculate data size for stability checks
    df_resampled = resample_trends(df_raw, resample_freq)
    n_available = len(df_resampled)

    st.markdown("---")
    st.subheader("2. Window Strategy")
    window_type = st.radio(
        "Window Logic",
        ["Expanding Window", "Fixed/Sliding Window"],
        help="Expanding: starts at zero and grows. Fixed: slides a constant-size box.",
    )

    # Robust slider bounds checking
    # SARIMA needs more data for seasonal fitting, so we set min to 2 cycles
    min_train = int(yearly_period * 2)
    max_train = int(max(min_train + 1, n_available - 10))

    train_size = st.slider(
        "Train Window Size",
        min_value=min_train,
        max_value=max_train,
        value=int(min(yearly_period * 3, max_train)),
        help="Minimum history needed. SARIMA requires at least 2 full seasonal cycles to be stable.",
    )

    max_horizon = int(max(1, n_available - train_size - 1))
    horizon = st.slider(
        "Forecast Horizon (H)",
        1,
        min(yearly_period, max_horizon),
        value=int(min(yearly_period / 4, max_horizon)),
        help="How many steps ahead to predict in each fold.",
    )

    st.markdown("---")
    st.subheader("3. Model for Simulation")
    model_options = ["Naive", "Seasonal Naive", "Global Mean"]
    # Seasonal models with a 365-day season are far too slow to refit per fold.
    if resample_freq != "Daily":
        model_options += [
            "Holt-Winters",
            "Random Forest (ML)",
            "SARIMA (1,0,0)x(0,1,1)",
        ]
    model_choice = st.selectbox("Test Model", model_options, index=1)
    if resample_freq == "Daily":
        st.caption(
            "Holt-Winters, Random Forest and SARIMA are available at Weekly or "
            "Monthly resolution.",
        )
    if "SARIMA" in model_choice:
        st.info(f"Using SARIMA: $(1, 0, 0) \\times (0, 1, 1)_{{{yearly_period}}}$")
        st.caption(
            "Fitting statistical models over many folds is slow. Please be patient.",
        )

    # Slow models refit once per fold: by default, start one fold per season
    # (~12 weekly folds, ~15 s) instead of one per horizon (~48 folds, ~60 s).
    slow_model = model_choice in SLOW_MODEL_SECONDS
    auto_stride = max(horizon, yearly_period) if slow_model else horizon
    step_input = st.number_input(
        "Step Size (Stride)",
        value=0,
        min_value=0,
        help="How far the cut-off date moves between folds. 0 = automatic: the "
        "horizon length, or one full season for slow models. Smaller values mean "
        "more folds and a smoother error plot, but take longer.",
    )
    step_size = step_input if step_input > 0 else auto_stride
    if step_input == 0 and slow_model:
        st.caption(
            f"Automatic stride: {step_size} steps (one fold per season) to keep "
            f"{model_choice} fast. Set a smaller step size for more folds.",
        )

# --- Main UI ---
st.title("⏱️ Time-Series Cross-Validation")
page_intro(
    "A single backtest can be lucky or unlucky. Cross-validation repeats the backtest "
    "at many cut-off dates (*folds*) and averages the errors, so you can see how "
    "reliable a model really is.",
    [
        "Look at the timeline chart: each row is one fold. The model trains on the "
        "first part and is tested on the part right after it.",
        "Switch between **Expanding** and **Fixed/Sliding** window and watch how the "
        "training part changes.",
        "Compare **Naive** and **Seasonal Naive**: which has the lower average MAE, "
        "and whose errors are more stable across folds?",
    ],
)

# --- Data Processing ---
n_total = len(df_resampled)

# --- Final Stability Check ---
if train_size + horizon > n_total:
    st.error(
        f"Configuration Impossible: Train Size ({train_size}) + Horizon ({horizon}) exceeds total data points ({n_total}).",
    )
    st.stop()

# --- Cross-Validation Logic ---
fold_preds = []
metrics = []
fold_viz_data = []
failed_folds = []

# Iteration Logic
start_idx = train_size
iteration_range = list(range(start_idx, n_total - horizon + 1, step_size))
num_folds = len(iteration_range)

if model_choice in SLOW_MODEL_SECONDS and num_folds > 20:
    st.warning(
        f"⏳ {num_folds} folds with {model_choice} take about "
        f"{num_folds * SLOW_MODEL_SECONDS[model_choice]:.0f} s the first time "
        "(results are cached afterwards). Increase the 'Step Size' for fewer folds.",
    )

# Setup progress bar
progress_bar = st.progress(0)
status_text = st.empty()

for fold_idx, current_end in enumerate(iteration_range):
    status_text.text(f"Processing Fold {fold_idx + 1} of {num_folds}...")

    # 1. Determine Window Bounds
    train_start = 0 if window_type == "Expanding Window" else (current_end - train_size)
    train_end = current_end
    test_start = current_end
    test_end = current_end + horizon

    # Safety Check for bounds
    if test_end > n_total:
        break

    # 2. Extract Data
    y_train = df_resampled["y"].values[train_start:train_end]
    y_test = df_resampled["y"].values[test_start:test_end]

    # 3. Model Logic
    dates = df_resampled["ds"].to_numpy()
    y_pred, error = forecast_fold(
        y_train,
        horizon,
        model_choice,
        yearly_period,
        dates[train_start:train_end],
        dates[test_start:test_end],
    )
    if error:
        failed_folds.append((fold_idx + 1, error))
    fold_preds.append(
        {
            "train": (dates[train_start], dates[train_end - 1]),
            "test_dates": dates[test_start:test_end],
            "pred": np.asarray(y_pred),
        },
    )

    # 4. Calculate Metrics
    metrics.append(
        {
            "Fold": fold_idx + 1,
            **forecast_metrics(y_test, y_pred),
            "Test_Start": df_resampled["ds"].iloc[test_start],
        },
    )

    # 5. Visual Representation Data
    # Use index - 1 for End to prevent out-of-bounds timestamp access
    fold_viz_data.append(
        {
            "Fold": fold_idx + 1,
            "Start": df_resampled["ds"].iloc[train_start],
            "End": df_resampled["ds"].iloc[train_end - 1],
            "Type": "Train",
        },
    )
    fold_viz_data.append(
        {
            "Fold": fold_idx + 1,
            "Start": df_resampled["ds"].iloc[test_start],
            "End": df_resampled["ds"].iloc[test_end - 1],
            "Type": "Test",
        },
    )

    progress_bar.progress((fold_idx + 1) / num_folds)

status_text.empty()
progress_bar.empty()

if not metrics:
    st.warning("No folds could be generated with the current settings.")
    st.stop()

metrics_df = pd.DataFrame(metrics)
viz_df = pd.DataFrame(fold_viz_data)

st.markdown(
    f"### Evaluating **{model_choice}** across **{len(metrics_df)} "
    f"fold{'s' if len(metrics_df) > 1 else ''}**",
)
if failed_folds:
    first_fold, first_error = failed_folds[0]
    st.warning(
        f"⚠️ {model_choice} failed to fit in {len(failed_folds)} of "
        f"{len(metrics_df)} folds (first: fold {first_fold}, `{first_error}`). "
        "Those folds use a Naive forecast (repeat the last value) instead, so the "
        "scores below are partly Naive scores. Try a longer train window.",
    )

# Top Level Stats
m1, m2, m3 = st.columns(3)
with m1:
    metric_card("Avg. MAE", f"{metrics_df['MAE'].mean():.2f}")
with m2:
    metric_card("Avg. RMSE", f"{metrics_df['RMSE'].mean():.2f}")
with m3:
    metric_card("Avg. MAPE", f"{metrics_df['MAPE'].mean():.1f}%")

st.markdown("<br>", unsafe_allow_html=True)

# 0. One fold at a time
st.subheader("🔍 Step through the folds")
fold_no = 1
if len(fold_preds) > 1:
    fold_no = st.slider(
        "Fold",
        1,
        len(fold_preds),
        1,
        help="Each fold trains on the shaded period and forecasts the period right "
        "after it.",
    )
fold = fold_preds[fold_no - 1]
train_start_ts, train_end_ts = (pd.Timestamp(d) for d in fold["train"])
test_end_ts = pd.Timestamp(fold["test_dates"][-1])
# Show at most ~4 years before the test period so the forecast stays readable
first_shown = max(train_start_ts, train_end_ts - pd.DateOffset(years=4))
context = df_resampled[
    (df_resampled["ds"] >= first_shown)
    & (df_resampled["ds"] <= test_end_ts + pd.DateOffset(months=3))
]
train_band = (
    alt.Chart(pd.DataFrame({"start": [first_shown], "end": [train_end_ts]}))
    .mark_rect(color="#8b5cf6", opacity=0.15)
    .encode(x="start:T", x2="end:T")
)
actual_line = (
    alt.Chart(context)
    .mark_line(color="#94a3b8")
    .encode(x=alt.X("ds:T", title="Date"), y=alt.Y("y:Q", title="Interest Score"))
)
pred_line = (
    alt.Chart(pd.DataFrame({"ds": fold["test_dates"], "y": fold["pred"]}))
    .mark_line(color="#f87171", strokeDash=[5, 5], strokeWidth=2.5)
    .encode(x="ds:T", y="y:Q")
)
st.altair_chart(
    (train_band + actual_line + pred_line).properties(height=260).interactive(),
    width="stretch",
)
fold_mae = metrics_df.loc[fold_no - 1, "MAE"]
st.caption(
    f"Fold {fold_no}: trained on the shaded period, forecast in red dashes. "
    f"MAE in this fold: **{fold_mae:.2f}**. Move the slider and watch the error "
    "change from fold to fold.",
)

# 1. Visualizing the Folds
st.subheader("📅 Cross-Validation Strategy & Data Coverage")
st.write(
    "The bars show the sliding windows, while the line shows the raw interest data to highlight seasonal coverage.",
)

# Window Bars
fold_chart = (
    alt.Chart(viz_df)
    .mark_bar(height=10 if len(metrics_df) > 20 else 20, opacity=0.4)
    .encode(
        x=alt.X("Start:T", title="Date Timeline"),
        x2="End:T",
        y=alt.Y("Fold:O", title="Iteration (Fold)", sort="ascending"),
        color=alt.Color(
            "Type:N",
            scale=alt.Scale(domain=["Train", "Test"], range=["#475569", "#8b5cf6"]),
            title="Window Role",
        ),
        tooltip=["Fold", "Type", "Start", "End"],
    )
)

# Raw Data Line (Layered in background)
raw_line = (
    alt.Chart(df_resampled)
    .mark_line(color="#64748b", strokeWidth=1.5, opacity=0.8)
    .encode(
        x="ds:T",
        y=alt.Y("y:Q", title="Raw Interest Score"),
    )
)

# Layering with independent Y-axes and FIXED height
combined_strategy = (
    alt.layer(raw_line, fold_chart)
    .resolve_scale(
        y="independent",
    )
    .properties(height=500)
)

st.altair_chart(combined_strategy, width="stretch")

# 2. Performance Over Time
st.markdown("---")
st.subheader("📈 Error Metrics across Folds")
st.write("Does the model perform worse during certain years or seasons?")

metric_to_plot = st.radio(
    "Select Metric to View",
    ["MAE", "RMSE", "MAPE"],
    horizontal=True,
)

error_chart = (
    alt.Chart(metrics_df)
    .mark_line(point=True, color="#8b5cf6")
    .encode(
        x=alt.X("Test_Start:T", title="Test Window Start"),
        y=alt.Y(f"{metric_to_plot}:Q", title=metric_to_plot),
        tooltip=["Fold", "Test_Start", "MAE", "RMSE", "MAPE"],
    )
    .properties(height=300)
    .interactive()
)

st.altair_chart(error_chart, width="stretch")

# --- Educational Deep Dive ---
st.markdown("---")
with st.expander("📚 Deep Dive: Time-Series Cross-Validation Concepts", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 1. Why can't we use K-Fold?")
        st.write("""
        Standard **K-Fold Cross-Validation** randomly assigns data points to folds. In time series, this is illegal because:
        - It violates the **Temporal Order**: You might end up using data from 2024 to predict 2012.
        - **Autocorrelation**: Data points are not independent. Knowing today's interest score makes it very easy to guess tomorrow's score if you have tomorrow's data in your training set.
        
        **Time-Series CV** ensures that every test set is strictly chronologically *after* its corresponding training set.
        """)

    with c2:
        st.markdown("#### 2. Strategy Comparison")
        st.write(f"**Current Strategy:** {window_type}")
        if window_type == "Expanding Window":
            st.write("""
            The **Expanding Window** (or Cumulative) approach keeps all history. 
            - **Pros**: The model has maximum information and can learn long-term patterns better.
            - **Cons**: Training can become slow as history grows, and very old, irrelevant data might confuse the model.
            """)
        else:
            st.write("""
            The **Sliding Window** approach only keeps the most recent $N$ observations.
            - **Pros**: Adapts quickly to new trends or structural changes in the market.
            - **Cons**: It "forgets" what happened years ago, which is bad if the data is highly seasonal.
            """)

    st.markdown("---")
    st.markdown("#### 3. Parameter Tuning Guide")
    t1, t2, t3 = st.columns(3)
    with t1:
        st.write("**Forecast Horizon ($H$)**")
        st.info(
            "Larger horizons are harder. Error metrics usually increase significantly as you try to look further into the future.",
        )
    with t2:
        st.write("**Train Window Size**")
        st.info(
            "Seasonal models (Seasonal Naive, Holt-Winters, SARIMA) need at least one full season to copy, and two (e.g. 104 weeks) to learn the year-over-year pattern reliably. Naive and Global Mean work with any window.",
        )
    with t3:
        st.write("**Step Size**")
        st.info(
            "Controls how many simulations we run. A small step size (e.g., 1 week) provides a very smooth error plot but takes longer to compute, especially with SARIMA.",
        )

takeaway(
    "Time-series data must never be shuffled: a model may only learn from the past "
    "to predict the future. Judge a model by its average error across many folds, "
    "not by one lucky split.",
)

st.markdown("---")
st.caption(
    "Cross-Validation Playground: Visualizing the rigor of time-series backtesting using statistical and baseline engines.",
)
