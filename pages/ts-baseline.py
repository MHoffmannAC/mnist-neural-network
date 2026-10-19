import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages.utils.ts import (
    FREQ_MAP,
    PERIOD_MAP,
    UNIT_MAP,
    forecast_metrics,
    load_nfl_trends,
    resample_trends,
)
from pages.utils.ts_models import BASELINE_MODELS, baseline_forecast
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    takeaway,
    term,
)

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Baseline NFL Playground")

# Custom CSS for the Playground aesthetic
apply_base_css("green")


# --- Load Data ---
df_raw = load_nfl_trends()

# --- Sidebar ---
with st.sidebar:
    st.title("📉 Baseline Configuration")
    advanced = advanced_mode()

    model_type = st.radio("Select Baseline Model", BASELINE_MODELS, index=1)

    st.markdown("---")
    st.subheader("1. Data Resampling")
    resample_freq = st.selectbox(
        "Time Resolution",
        ["Daily", "Weekly", "Monthly"],
        index=1,
        help=term("resolution"),
    )

    current_freq = FREQ_MAP[resample_freq]
    yearly_period = PERIOD_MAP[resample_freq]

    st.markdown("---")
    st.subheader("2. Mode & Horizon")

    validation_mode = st.toggle(
        "Validation Mode (Backtest)",
        value=True,
        help="Uses the last year of data to test accuracy.",
    )

    val_window = yearly_period

    if validation_mode:
        st.info(f"Testing on the final {val_window} {resample_freq} steps.")
        periods = val_window
    else:
        horizon_max = yearly_period * 2
        periods = st.slider(
            f"{resample_freq} Steps to Forecast",
            1,
            int(horizon_max),
            int(yearly_period),
        )

    st.markdown("---")
    st.subheader("3. Model Settings")

    seasonal_m = yearly_period
    recent_k = 10
    trend_type = "Additive"

    if not advanced and model_type in ("Seasonal Naive", "Trend Seasonal"):
        st.caption(
            f"Seasonal period: one year ({yearly_period} steps). "
            "Turn on Advanced mode to change it.",
        )
    elif model_type in ("Seasonal Naive", "Trend Seasonal"):
        seasonal_m = st.number_input(
            "Seasonal Period (m)",
            value=yearly_period,
            min_value=1,
            help="How many steps back to look for the matching seasonal value.",
        )
        if model_type == "Trend Seasonal":
            trend_type = st.radio(
                "Trend Type",
                ["Additive", "Multiplicative"],
                index=0,
                help="Additive adds a linear drift. Multiplicative scales the cycle by a growth factor.",
            )

    elif model_type == "Recent Mean":
        recent_k = st.slider(
            "Window Size (k)",
            2,
            yearly_period * 2,
            yearly_period,
            help="Average of the last k observations.",
        )

    st.markdown("---")
    st.subheader("4. Visualization View")
    view_mode = st.radio(
        "Display Window",
        ["Full History", "Last 3 Years", "Last 12 Months"],
    )

# --- Processing Resampled Data ---
df_processed = resample_trends(df_raw, resample_freq)


# --- Model Execution ---
def run_baseline_engine(data, m_type, steps, is_validation, m_val, k_val, t_type):
    values = data["y"].to_numpy()
    train_series = values[:-steps] if is_validation else values
    test_series = values[-steps:] if is_validation else None
    forecast = baseline_forecast(
        train_series,
        steps,
        m_type,
        m=int(m_val),
        k=int(k_val),
        trend_type=t_type,
    )
    return forecast, test_series


# Run engine
forecast_vals, actual_vals = run_baseline_engine(
    df_processed,
    model_type,
    periods,
    validation_mode,
    seasonal_m,
    recent_k,
    trend_type,
)

# --- Data Preparation for Visualization ---
last_train_date = (
    df_processed["ds"].iloc[-periods - 1]
    if validation_mode
    else df_processed["ds"].max()
)
future_dates = pd.date_range(
    start=last_train_date,
    periods=periods + 1,
    freq=current_freq,
)[1:]

df_forecast = pd.DataFrame(
    {
        "ds": future_dates,
        "y": forecast_vals,
        "Type": "Validation Prediction" if validation_mode else "Forecast",
    },
)

if validation_mode:
    df_historical = df_processed.iloc[:-periods].copy()
    df_historical["Type"] = "Actual (Training)"
    df_ground_truth = df_processed.tail(periods).copy()
    df_ground_truth["Type"] = "Actual (Ground Truth)"
    plot_df = pd.concat([df_historical, df_forecast, df_ground_truth])
else:
    df_actual = df_processed.copy()
    df_actual["Type"] = "Actual"
    plot_df = pd.concat([df_actual, df_forecast])

# View Windows
last_date = df_processed["ds"].max()
if view_mode == "Last 3 Years":
    plot_df = plot_df[plot_df["ds"] >= (last_date - pd.DateOffset(years=3))]
elif view_mode == "Last 12 Months":
    plot_df = plot_df[plot_df["ds"] >= (last_date - pd.DateOffset(months=12))]

# --- Main UI ---
st.title(f"📊 {model_type} Baseline")
page_intro(
    "A baseline is the simplest forecast you can make, like *next week looks like "
    "this week*. It needs no training and sets the bar that every real model has to "
    "beat. The data is the daily Google search interest in **NFL** from 2010 to 2024.",
    [
        "Pick **Naive**: the forecast is a flat line, because it just repeats the "
        "last value it has seen.",
        "Switch to **Seasonal Naive**: it copies the last full year, so the forecast "
        "already follows the NFL calendar.",
        "Keep *Validation Mode* on and compare the **MAE** of different baselines. "
        "Lower MAE means smaller errors on average.",
    ],
)
st.markdown(f"### Establishing a performance floor at **{resample_freq}** resolution")

# Metrics
m1, m2, m3 = st.columns(3)

if validation_mode:
    scores = forecast_metrics(actual_vals, forecast_vals)
    mae, rmse = scores["MAE"], scores["RMSE"]
    with m1:
        metric_card("Mean Absolute Error (MAE)", f"{mae:.2f}")
    with m2:
        metric_card("Root Mean Sq. Error (RMSE)", f"{rmse:.2f}")
    with m3:
        metric_card("Validation Period", "Last Year")

    # Same split for every baseline, so students can see which one sets the bar
    with st.expander("🏁 How do all baselines compare on this split?", expanded=True):
        rows = []
        for name in BASELINE_MODELS:
            preds, _ = run_baseline_engine(
                df_processed, name, periods, True, seasonal_m, recent_k, trend_type,
            )
            rows.append({"Baseline": name, **forecast_metrics(actual_vals, preds)})
        comparison = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
        comparison.index += 1
        st.dataframe(
            comparison.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE": "{:.1f}%"})
            .apply(
                lambda row: [
                    "font-weight: bold; color: #34d399"
                    if row["Baseline"] == model_type
                    else ""
                ]
                * len(row),
                axis=1,
            ),
            width="stretch",
        )
        st.caption(
            f"Your selection (**{model_type}**) is highlighted. The best baseline's "
            "MAE is the bar every real model has to beat.",
        )
else:
    with m1:
        metric_card("Forecast Horizon", f"{periods} {UNIT_MAP[resample_freq]}")
    with m2:
        metric_card("Avg Predicted Value", f"{np.mean(forecast_vals):.1f}")
    with m3:
        metric_card("Model Logic", f"{model_type}")

st.markdown("<br>", unsafe_allow_html=True)

# Main Plot
st.subheader(
    "📅 Baseline Comparison"
    if validation_mode
    else f"📅 {resample_freq} Baseline Forecast",
)

color_map = {
    "Actual": "#94a3b8",
    "Actual (Training)": "#94a3b8",
    "Actual (Ground Truth)": "#f8fafc",
    "Forecast": "#10b981",
    "Validation Prediction": "#f87171",
}

present_types = [t for t in color_map if t in plot_df["Type"].unique()]
color_domain = present_types
color_range = [color_map[t] for t in present_types]

base = alt.Chart(plot_df).encode(
    x=alt.X("ds:T", title="Date"),
    y=alt.Y("y:Q", title="Interest Score (Mean)"),
    color=alt.Color(
        "Type:N",
        scale=alt.Scale(domain=color_domain, range=color_range),
        legend=alt.Legend(title="Data Series"),
    ),
    tooltip=[
        alt.Tooltip("ds:T", title="Date"),
        alt.Tooltip("y:Q", title="Score", format=".1f"),
        alt.Tooltip("Type:N"),
    ],
)

historical_line = base.transform_filter(
    (alt.datum.Type == "Actual") | (alt.datum.Type == "Actual (Training)"),
).mark_line(opacity=0.7)

prediction_line = base.transform_filter(
    (alt.datum.Type == "Forecast") | (alt.datum.Type == "Validation Prediction"),
).mark_line(strokeDash=[5, 5])

ground_truth_points = base.transform_filter(
    alt.datum.Type == "Actual (Ground Truth)",
).mark_point(size=60, filled=True, opacity=1.0)

st.altair_chart(
    alt.layer(historical_line, prediction_line, ground_truth_points)
    .properties(
        width="container",
        height=500,
    )
    .interactive(),
    width="stretch",
)

# --- Details Section ---
DRIFT_NOTE = (
    "⚠️ The slope only uses the very first and the very last observation. One "
    "unusual value at either end tilts the whole forecast, so drift is a rough guide, "
    "not a trend estimate."
)

st.markdown("---")
c1, c2 = st.columns(2)

with c1:
    st.subheader("Model Definition")
    st.info(
        "💡 **Notation Guide:** $y$ = Interest Score, $t$ = Current Time, $h$ = Forecast Steps, $m$ = Seasonal Period.",
    )
    if model_type == "Naive":
        st.write("The future is exactly like the most recent observation:")
        st.write(r"$$\hat{y}_{t+h} = y_t$$")
    elif model_type == "Seasonal Naive":
        st.write(
            f"The future follows the exact pattern of the last cycle ($m={seasonal_m}$):",
        )
        st.write(r"$$\hat{y}_{t+h} = y_{t+h-m}$$")
    elif model_type == "Trend Naive (Drift)":
        st.write(
            "Allows the naive forecast to increase or decrease over time based on the average historical change (Drift):",
        )
        st.write(r"$$\hat{y}_{t+h} = y_t + h \left( \frac{y_t - y_1}{t-1} \right)$$")
        st.caption(DRIFT_NOTE)
    elif model_type == "Trend Seasonal":
        if trend_type == "Additive":
            st.write(
                f"Combines the seasonal pattern ($m={seasonal_m}$) with a linear drift component:",
            )
            st.write(
                r"$$\hat{y}_{t+h} = y_{t+h-m} + h \left( \frac{y_t - y_1}{t-1} \right)$$",
            )
            st.caption(DRIFT_NOTE)
        else:
            st.write(
                f"Scales the seasonal pattern ($m={seasonal_m}$) by a multiplicative growth factor ($r$):",
            )
            st.write(r"$$\hat{y}_{t+h} = y_{t+h-m} \times r^h$$")
    elif model_type == "Mean":
        st.write("Assumes the future will regress to the long-term historical mean:")
        st.write("$$\\hat{y}_{t+h} = \\bar{y}$$")
    else:
        st.write(
            f"Averages the last **{recent_k}** periods to smooth out noise while respecting the current level.",
        )

with c2:
    st.subheader("The Importance of Baselines")
    st.markdown(
        """
    <div class="explanation-box">
    <b>Drift and Trend baselines</b> are essential for data that shows clear growth. 
    <br><br>
    NFL interest roughly doubled from 2010 to 2024. A standard Naive model will tend to under-predict because it ignores the multi-year growth trend. 
    <br><br>
    If a more complex model cannot beat the best baseline, it is not capturing anything the baseline doesn't already know.
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.page_link(
        "pages/ts-leaderboard.py",
        label="See how every model compares on the Leaderboard",
        icon=":material/leaderboard:",
    )

takeaway(
    "On strongly seasonal data like NFL interest, **Seasonal Naive** is surprisingly "
    "hard to beat. Remember its MAE: every model on the following pages has to do "
    "better than that to be worth the extra complexity.",
)

st.markdown("---")
st.caption(
    "Baseline Playground: Naive, Seasonal Naive, Mean, Recent Mean, Drift, and Trend-Seasonal implementations.",
)
