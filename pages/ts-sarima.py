import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf

from pages.utils.ts import (
    FREQ_MAP,
    PERIOD_MAP,
    forecast_metrics,
    load_nfl_trends,
    resample_trends,
)
from pages.utils.ts_models import fit_sarima
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    takeaway,
    term,
)

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Classical NFL Playground")

# Custom CSS for the Playground aesthetic
apply_base_css("blue")
st.markdown(
    """
<style>
    .summary-box {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 0.5rem;
        padding: 1rem;
        font-family: 'Fira Code', monospace;
        font-size: 0.8rem;
        color: #93c5fd;
        overflow-x: auto;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Seasonal SARIMA on daily data with long periods (e.g. s=365) takes minutes and
# can exhaust memory on Streamlit Cloud.
MAX_DAILY_SEASONAL_PERIOD = 31
RESIDUAL_LAGS = 10


# --- Load Data ---
df_raw = load_nfl_trends()

# --- Sidebar ---
with st.sidebar:
    st.title("📈 Model Configuration")
    advanced = advanced_mode()

    model_type = st.radio(
        "Select Model Architecture",
        ["AR (AutoRegressive)", "ARIMA (Integrated)", "SARIMA (Seasonal)"],
        index=0,
    )

    st.markdown("---")
    st.subheader("1. Data Resampling")
    resample_freq = st.selectbox(
        "Time Resolution",
        ["Daily", "Weekly", "Monthly"],
        index=1,
        help="Aggregates data. ARIMA often performs better on Weekly or Monthly totals by smoothing daily spikes. "
        "There is no Yearly option: ~15 yearly points are too few to fit ARIMA.",
    )

    current_freq = FREQ_MAP[resample_freq]
    yearly_period = PERIOD_MAP[resample_freq]

    st.markdown("---")
    st.subheader("2. Mode & Horizon")

    validation_mode = st.toggle(
        "Validation Mode (Backtest)",
        value=False,
        help="Uses a portion of the historical data to test accuracy instead of forecasting the future.",
    )

    window_map = {"D": 365, "W": 52, "ME": 12}
    default_val_window = window_map[current_freq]

    if validation_mode:
        # User decides how long the validation window is
        periods = st.slider(
            f"Validation Window ({resample_freq} steps)",
            1,
            int(3 * default_val_window),
            int(default_val_window),
            help="The number of steps to hide from training and use for testing.",
        )
        st.info(
            f"Training on data up to {periods} {resample_freq} steps ago.",
        )
    else:
        horizon_max = 2 * window_map[current_freq]
        periods = st.slider(
            f"{resample_freq} Steps to Forecast",
            1,
            int(2 * horizon_max),
            int(horizon_max),
        )

    st.markdown("---")
    st.subheader("3. Model Parameters")

    # Guided mode keeps the orders small; Advanced allows up to two years of lags
    max_order = yearly_period * 2 if advanced else 5
    p = st.slider("p (Lag Order)", 0, max_order, 0, help=term("p"))

    # Differencing is now available for AR as well to handle non-stationarity
    d = st.slider(
        "d (Degree of Differencing)",
        0,
        3,
        0,
        help="Stabilizes the mean. Essential for AR models when the data has a trend.",
    )

    q = 0
    if model_type in ["ARIMA (Integrated)", "SARIMA (Seasonal)"]:
        q = st.slider("q (Moving Average Order)", 0, max_order, 0, help=term("q"))

    P, D, Q, s = 0, 0, 0, 0
    if model_type == "SARIMA (Seasonal)":
        st.markdown("**Seasonal Component**")
        P = st.slider("P (Seasonal AR)", 0, 5 if advanced else 2, 0, help=term("P"))
        D = st.slider("D (Seasonal Diff)", 0, 3 if advanced else 1, 0, help=term("D"))
        Q = st.slider("Q (Seasonal MA)", 0, 5 if advanced else 2, 0, help=term("Q"))

        # Smart suggestions for 's' based on frequency
        s_default = 7 if current_freq == "D" else yearly_period
        if advanced:
            s = st.number_input(
                "s (Seasonal Period)",
                value=s_default,
                min_value=1,
                help=term("seasonal_period"),
            )
        else:
            s = s_default
            st.caption(f"Seasonal period s = {s} (one {'week' if s == 7 else 'year'}).")

        if s > 1 and P > 0 and p >= s:
            st.warning(f"⚠️ **Lag Conflict:** Reduce p below {s} or set P to 0.")

        if current_freq == "D" and s > MAX_DAILY_SEASONAL_PERIOD:
            st.warning(
                f"⚠️ **Too slow:** s={s} on daily data is not feasible. "
                "Switch to Weekly resolution (s=52) to model yearly seasonality.",
            )

    st.markdown("---")
    st.subheader("4. Diagnostics")
    st.caption("Work through the steps in order before tuning p, d and q.")
    diag_decomp = st.checkbox("Step 1: Decomposition", value=False)

    # Selection for Decomposition Mode and Period
    decomp_mode = "additive"
    decomp_period = yearly_period
    if diag_decomp and advanced:
        decomp_mode = st.radio(
            "Decomp Mode",
            ["additive", "multiplicative"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
        )
        decomp_period = st.number_input(
            "Decomp Period",
            value=yearly_period,
            min_value=1,
            help="Number of observations per cycle for decomposition (e.g., 7 for daily weekly cycles, 365 for yearly).",
        )

    diag_adf = st.checkbox(
        "Step 2: ADF (Stationarity Test)",
        value=False,
        help=term("stationarity"),
    )
    diag_corr = st.checkbox(
        "Step 3: Correlation (ACF/PACF)",
        value=False,
        help=f"{term('acf')} {term('pacf')}",
    )

    # Shared differencing order for diagnostics
    diag_diff_order = 0
    adf_max_lags = None
    if (diag_corr or diag_adf) and not advanced:
        diag_diff_order = d
        st.caption(f"Diagnostics use your differencing d = {d}.")
    elif diag_corr or diag_adf:
        diag_diff_order = st.slider(
            "Diagnostic Differencing Order",
            0,
            3,
            0,
            help="Difference the data for the diagnostic plots/test below to achieve stationarity.",
        )

        if diag_adf:
            # User can decide the maxlag for ADF to see through noise
            adf_max_lags_val = st.slider(
                "ADF Max Lags",
                0,
                int(yearly_period * 1.5),
                0,
                help="Maximum lags used in the ADF regression. 0 = Automatic. Large values help account for long cycles.",
            )
            adf_max_lags = adf_max_lags_val if adf_max_lags_val > 0 else None

    if diag_corr:
        n_lags_to_show = st.slider(
            "Diagnostic Lags to Analyze",
            min_value=5,
            max_value=yearly_period * 4,
            value=365 if current_freq == "D" else yearly_period * 2,
            help="Higher lags reveal longer-term seasonal cycles.",
        )

    st.markdown("---")
    st.subheader("5. Visualization View")
    view_mode = st.radio(
        "Display Window",
        ["Full History", "Last 3 Years", "Last 12 Months"],
    )

# --- Processing Resampled Data ---
df_processed = resample_trends(df_raw, resample_freq)


# --- Model Execution ---
# Bounded so that every slider combination tried by every student doesn't pile up.
@st.cache_data(max_entries=32, show_spinner=False)
def run_timeseries_engine(data, m_type, p, d, q, P, D, Q, s, steps, is_validation):
    if is_validation:
        train_series = data["y"].values[:-steps]
        test_series = data["y"].values[-steps:]
    else:
        train_series = data["y"].values
        test_series = None

    try:
        if m_type == "AR (AutoRegressive)":
            if d == 0:
                # Standard AR on levels
                model = AutoReg(train_series, lags=p)
                res = model.fit()
                forecast = res.predict(
                    start=len(train_series),
                    end=len(train_series) + steps - 1,
                )
                aic, summary = res.aic, str(res.summary())
                resid = np.asarray(res.resid)
            else:
                # Differenced AR (ARI model) handled via SARIMAX for automatic integration back to original scale
                res = fit_sarima(train_series, (p, d, 0), enforce=True)
                forecast = res.get_forecast(steps=steps).predicted_mean
                aic, summary = res.aic, str(res.summary())
                resid = np.asarray(res.resid)

        elif m_type == "ARIMA (Integrated)":
            res = fit_sarima(train_series, (p, d, q), enforce=True)
            forecast = res.get_forecast(steps=steps).predicted_mean
            aic, summary = res.aic, str(res.summary())
            resid = np.asarray(res.resid)

        elif m_type == "SARIMA (Seasonal)":
            if s > 1 and P > 0 and p >= s:
                return (
                    None,
                    None,
                    f"Invalid Model: p={p} >= s={s} with P={P}.",
                    None,
                    None,
                )
            if s > len(train_series) / 2:
                return (
                    None,
                    None,
                    f"Seasonal period {s} too large for training size.",
                    None,
                    None,
                )

            res = fit_sarima(train_series, (p, d, q), (P, D, Q, s), enforce=True)
            forecast = res.get_forecast(steps=steps).predicted_mean
            aic, summary = res.aic, str(res.summary())
            resid = np.asarray(res.resid)

    except Exception as e:
        return None, None, f"System Error: {e!s}", None, None

    return forecast, aic, summary, test_series, resid


# Run engine
if (
    model_type == "SARIMA (Seasonal)"
    and current_freq == "D"
    and s > MAX_DAILY_SEASONAL_PERIOD
):
    st.error(
        f"A seasonal period of s={s} on daily data would take too long to fit. "
        f"Use s ≤ {MAX_DAILY_SEASONAL_PERIOD} (e.g. 7 for the weekly cycle), or switch "
        "the resolution to Weekly and use s=52 for the yearly cycle.",
    )
    st.stop()

with st.spinner("Calculating statistical projections..."):
    forecast_vals, model_aic, model_summary, actual_vals, residuals = (
        run_timeseries_engine(
            df_processed,
            model_type,
            p,
            d,
            q,
            P,
            D,
            Q,
            s,
            periods,
            validation_mode,
        )
    )

# --- Data Preparation for Visualization ---
if forecast_vals is not None:
    # 1. Create the Forecast/Prediction Dataframe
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
        # Data used for training
        df_historical = df_processed.iloc[:-periods].copy()
        df_historical["Type"] = "Actual (Training)"

        # Data used for ground truth check
        df_ground_truth = df_processed.tail(periods).copy()
        df_ground_truth["Type"] = "Actual (Ground Truth)"

        plot_df = pd.concat([df_historical, df_forecast, df_ground_truth])
    else:
        df_actual = df_processed.copy()
        df_actual["Type"] = "Actual"
        plot_df = pd.concat([df_actual, df_forecast])

    # 3. View Windows
    last_date = df_processed["ds"].max()
    if view_mode == "Last 3 Years":
        plot_df = plot_df[plot_df["ds"] >= (last_date - pd.DateOffset(years=3))]
    elif view_mode == "Last 12 Months":
        plot_df = plot_df[plot_df["ds"] >= (last_date - pd.DateOffset(months=12))]

# --- Main UI ---
st.title(f"📈 {model_type} Playground")
page_intro(
    "ARIMA models predict the next value from the series' own recent past (**AR**) "
    "and from their recent prediction errors (**MA**), after removing the trend by "
    "differencing (**I**). **SARIMA** adds the same ideas one season back, e.g. "
    "*the same week last year*.",
    [
        "Start with **AR** at *Weekly* resolution and slowly raise **p**. Watch how "
        "the forecast changes.",
        "Tick **ADF (Stationarity Test)**. If the series is not stationary, set "
        "**d = 1** and check again.",
        "Switch to **SARIMA**, set P = 1, D = 1, s = 52 and turn on *Validation Mode*. "
        "Does it beat the Seasonal Naive baseline?",
    ],
)
st.markdown(f"### Historical analysis at **{resample_freq}** resolution")

if forecast_vals is None:
    st.error(model_summary)
    st.stop()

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
        # Map frequency name to lowercase plural unit for the metric display
        unit_label = {
            "Daily": "days",
            "Weekly": "weeks",
            "Monthly": "months",
        }.get(resample_freq, "steps")
        metric_card("Validation Period", f"{periods} {unit_label}")
else:
    with m1:
        metric_card("Model AIC", f"{model_aic:.1f}")
    with m2:
        peak_f = np.max(forecast_vals)
        metric_card("Projected Peak", f"{peak_f:.1f}")
    with m3:
        metric_card("Observation Points", f"{len(df_processed)}")
    st.caption(f"ℹ️ **AIC:** {term('aic')}")

st.markdown("<br>", unsafe_allow_html=True)

# Main Forecast Plot
st.subheader(
    "📅 Accuracy Check: Actual vs. Predicted"
    if validation_mode
    else f"📅 {resample_freq} Interest Projection",
)

color_map = {
    "Actual": "#94a3b8",
    "Actual (Training)": "#94a3b8",
    "Actual (Ground Truth)": "#f8fafc",
    "Forecast": "#60a5fa",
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

final_chart = (
    alt.layer(historical_line, prediction_line, ground_truth_points)
    .properties(
        width="container",
        height=500,
    )
    .interactive()
)

st.altair_chart(final_chart, width="stretch")

# --- DIAGNOSTICS SECTION ---
if any([diag_decomp, diag_corr, diag_adf]):
    st.markdown("---")
    st.title("🔍 Model Diagnostics")

    # Shared differencing for ACF/PACF and ADF calculations
    diag_series = df_processed["y"].copy()
    for _ in range(diag_diff_order):
        diag_series = diag_series.diff().dropna()

    # 1. Decomposition
    if diag_decomp:
        st.subheader("Step 1: Classical Decomposition")
        st.write(
            f"Isolating Trend and Seasonality using **{decomp_mode.capitalize()}** logic (Period: {decomp_period}).",
        )

        try:
            # Multiplicative cannot handle 0 values, we add a tiny offset if needed
            working_series = df_processed["y"].copy()
            if decomp_mode == "multiplicative":
                working_series = working_series.replace(0, 0.0001)

            decomp = seasonal_decompose(
                working_series,
                model=decomp_mode,
                period=int(decomp_period),
            )

            decomp_df = pd.DataFrame(
                {
                    "ds": df_processed["ds"],
                    "Trend": decomp.trend,
                    "Seasonal": decomp.seasonal,
                    "Residual": decomp.resid,
                },
            ).melt("ds", var_name="Component", value_name="Value")

            # Stacked charts for decomposition with INDEPENDENT Y-scales
            decomp_chart = (
                alt.Chart(decomp_df)
                .mark_line(color="#60a5fa")
                .encode(
                    x=alt.X("ds:T", title=None),
                    y=alt.Y("Value:Q", title=None),
                    row=alt.Row(
                        "Component:N",
                        sort=["Trend", "Seasonal", "Residual"],
                        title=None,
                    ),
                )
                .properties(width="container", height=150)
                .interactive()
                .resolve_scale(
                    y="independent",
                )
            )

            st.altair_chart(decomp_chart, width="stretch")
        except Exception as e:
            st.error(f"Could not perform decomposition: {e}")

    # 2. ADF Test
    if diag_adf:
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("Step 2: Stationarity Test (ADF)")
        st.write("Checking if the series mean and variance are constant over time.")

        try:
            # Using diag_series which respects the Diagnostic Differencing Order
            # and adf_max_lags for deeper regression inspection
            adf_res = adfuller(diag_series, maxlag=adf_max_lags)
            adf_stat, p_val = adf_res[0], adf_res[1]

            stat_col, p_col, res_col = st.columns(3)
            stat_col.metric("ADF Statistic", f"{adf_stat:.3f}")
            p_col.metric("p-value", f"{p_val:.4f}")

            if p_val < 0.05:
                res_col.success("✅ Stationary (Series is stable)")
            else:
                res_col.error("❌ Non-Stationary (Needs Differencing)")

            st.caption(
                f"Testing series with differencing order: {diag_diff_order} | Max Lags: {adf_max_lags or 'Auto'}",
            )
        except Exception as e:
            st.error(f"Could not calculate ADF: {e}")

    # 3. Correlation Analysis
    if diag_corr:
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("Step 3: Correlation Analysis (ACF & PACF)")
        st.info(
            f"Showing correlations for data with **d={diag_diff_order}** differencing.",
        )

        # Using diag_series which respects the Diagnostic Differencing Order
        acf_vals = acf(diag_series, nlags=n_lags_to_show)
        pacf_vals = pacf(diag_series, nlags=n_lags_to_show)

        corr_df = pd.DataFrame(
            {
                "Lag": np.arange(len(acf_vals)),
                "ACF": acf_vals,
                "PACF": pacf_vals,
            },
        )

        conf_interval = 1.96 / np.sqrt(len(diag_series))
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**ACF (Autocorrelation)**")
            acf_chart = (
                alt.Chart(corr_df)
                .mark_bar(size=1 if n_lags_to_show > 200 else 3, color="#60a5fa")
                .encode(
                    x="Lag:O",
                    y="ACF:Q",
                )
            )
            conf_band = (
                alt.Chart(corr_df)
                .mark_area(opacity=0.1, color="#94a3b8")
                .encode(
                    x="Lag:O",
                    y=alt.datum(-conf_interval),
                    y2=alt.datum(conf_interval),
                )
            )
            st.altair_chart(
                (conf_band + acf_chart).properties(height=250),
                width="stretch",
            )

        with c2:
            st.markdown("**PACF (Partial Autocorrelation)**")
            pacf_chart = (
                alt.Chart(corr_df)
                .mark_bar(size=1 if n_lags_to_show > 200 else 3, color="#f87171")
                .encode(
                    x="Lag:O",
                    y="PACF:Q",
                )
            )
            st.altair_chart(
                (conf_band + pacf_chart).properties(height=250),
                width="stretch",
            )

# --- Step 4: Residual check ---
st.markdown("---")
st.subheader("🩺 Step 4: Is anything left to learn? (Residual check)")
# The first values are distorted by differencing start-up; skip them
burn_in = d + D * s + 1
resid = residuals[burn_in:]
n_train = len(df_processed) - (periods if validation_mode else 0)
if len(resid) > 2 * RESIDUAL_LAGS:
    n_lags = min(RESIDUAL_LAGS, len(resid) // 4)
    lb_p = float(acorr_ljungbox(resid, lags=[n_lags])["lb_pvalue"].iloc[0])
    r1, r2 = st.columns([2, 1])
    with r1:
        resid_df = pd.DataFrame(
            {
                # Residuals belong to the last len(resid) training points
                "ds": df_processed["ds"].iloc[n_train - len(resid) : n_train],
                "Residual": resid,
            }
        )
        resid_chart = (
            alt.Chart(resid_df)
            .mark_line(color="#60a5fa", strokeWidth=1)
            .encode(x=alt.X("ds:T", title="Date"), y=alt.Y("Residual:Q"))
        )
        zero = (
            alt.Chart(pd.DataFrame({"y": [0]}))
            .mark_rule(color="#f8fafc")
            .encode(y="y:Q")
        )
        st.altair_chart((resid_chart + zero).properties(height=220), width="stretch")
    with r2:
        st.metric(
            "Ljung-Box p-value",
            f"{lb_p:.3f}",
            help=f"Tests whether the first {n_lags} lags of the residuals are "
            "correlated. Above 0.05: no clear pattern left.",
        )
        if lb_p >= 0.05:
            st.success("✅ The leftovers look like random noise.")
        else:
            st.error(
                "❌ The leftovers still contain a pattern the model missed. Try other "
                "p/q values or add the seasonal part.",
            )
    st.caption(term("residual"))
else:
    st.info("Not enough residuals to run the check.")

# Summary Section
st.markdown("---")
col_info, col_sum = st.columns([1, 1.5])

with col_info:
    st.subheader("Statistical Interpretation")
    if validation_mode:
        st.write("""
        **Validation Window:**
        - **Red Dashed Line**: Model projection.
        - **White Points**: Real data.
        - **Grey Line**: History.
        """)
    else:
        st.write(
            "Tune model parameters to minimize AIC and improve forecasting behavior.",
        )

    st.info(
        "💡 **Diagnostics Tip:** If the AR model shows a poor fit on non-stationary data, try increasing the 'd' parameter to perform an ARI model.",
    )

with col_sum:
    st.subheader("📝 Statistical Summary")
    st.markdown(
        f'<div class="summary-box">{model_summary}</div>',
        unsafe_allow_html=True,
    )

# --- NEW EXTENSIVE EDUCATIONAL SECTION ---
st.markdown("---")
with st.expander(
    "📚 Deep Dive: Understanding the Classical Time Series Engine",
    expanded=False,
):
    st.write(f"### Current Selection: **{model_type}**")

    col_desc, col_comp = st.columns(2)

    with col_desc:
        if model_type == "AR (AutoRegressive)":
            st.markdown("#### 1. Model Description")
            st.write("""
            The **AutoRegressive (AR)** model operates on the premise that the future is a weighted linear combination of the past. 
            It is essentially a self-regression where $y_t$ is regressed on $y_{t-1}, y_{t-2}, ... y_{t-p}$.
            
            **Assumptions:**
            - **Stationarity**: The series must have a constant mean and variance over time. If not, the coefficients won't generalize.
            - **Linearity**: The relationship between past and future is linear.
            
            **Limitations:**
            - It struggles with 'Moving Average' noise (random shocks that persist).
            - It has no native understanding of seasonal cycles unless $p$ is set large enough to reach back to the previous year (e.g., $p=52$ for weekly).
            """)

        elif model_type == "ARIMA (Integrated)":
            st.markdown("#### 1. Model Description")
            st.write("""
            **ARIMA** stands for AutoRegressive Integrated Moving Average. It is the "Swiss Army Knife" of non-seasonal time series.
            - **AR (p)**: Uses past values.
            - **I (d)**: Differences the data to make it stationary (removing trends).
            - **MA (q)**: Uses past forecast errors to smooth out random shocks.
            
            **Assumptions:**
            - The residuals (errors) after fitting should resemble 'White Noise' (random scatter with no remaining pattern).
            
            **Limitations:**
            - While it can handle growth trends via differencing, it still ignores recurring seasonal spikes (like the Super Bowl) unless manually accounted for.
            """)

        else:  # SARIMA
            st.markdown("#### 1. Model Description")
            st.write("""
            **SARIMA** is the most complex classical model here. It adds a "Seasonal" component to ARIMA.
            It tracks patterns at two levels: the immediate day-to-day/week-to-week level AND the year-over-year level.
            
            **Assumptions:**
            - The series has a predictable, recurring cycle of length $s$.
            
            **Limitations:**
            - **Data Hunger**: Because it estimates seasonal AR and MA terms, it requires multiple years of data to achieve stability.
            - **Computation**: High values for $P, D, Q$ can make the model very slow to converge.
            """)

    with col_comp:
        st.markdown("#### 2. Comparative Analysis")
        if model_type == "AR (AutoRegressive)":
            st.write("""
            **How it differs from the others:**
            - Compared to **ARIMA**: AR lacks the "Moving Average" part, meaning it is less "forgiving" of random outliers or sudden shocks.
            - Compared to **SARIMA**: AR is much simpler but will almost certainly fail to capture the massive NFL peaks every February, as it treats them as random outliers rather than a cycle.
            """)
        elif model_type == "ARIMA (Integrated)":
            st.write("""
            **How it differs from the others:**
            - Compared to **AR**: ARIMA is more robust because of the **MA (q)** component, which helps the model recover from bad predictions.
            - Compared to **SARIMA**: ARIMA is better for data that has a trend but NO seasonal cycle. For NFL data, ARIMA will usually predict a flat or slightly sloped line that ignores the "football season" shape.
            """)
        else:  # SARIMA
            st.write("""
            **How it differs from the others:**
            - Compared to **AR/ARIMA**: SARIMA is the only one that understands the concept of a "Season." 
            - If you set $s=52$ (Weekly), SARIMA looks at what happened 52 weeks ago to help predict what happens today. This makes it the superior choice for NFL fan interest, which is highly cyclical.
            """)

    st.markdown("---")
    st.markdown("#### 3. Tuning Guide: How to Experiment")

    t1, t2, t3 = st.columns(3)
    with t1:
        st.write("**Finding the Trend ($d$)**")
        st.write("""
        Use the **ADF Test** in Diagnostics. Increase the **Diagnostic Differencing Order** until the test says 'Stationary'. 
        Then, set your model's **d** parameter to that same number.
        """)
    with t2:
        st.write("**Finding the Lags ($p, q$)**")
        st.write("""
        Check the **ACF and PACF** plots. 
        - If PACF cuts off at lag 2, try **p=2**.
        - If ACF cuts off at lag 1, try **q=1**.
        - Large spikes at the yearly period ($52$ for weekly) suggest you need **SARIMA**.
        """)
    with t3:
        st.write("**Monitoring Success**")
        st.write("""
        - **AIC**: Lower is better. It rewards accuracy but penalizes you for making the model too complex.
        - **MAE/RMSE**: In Validation Mode, these tell you exactly how many 'points' off your prediction was from reality.
        """)

takeaway(
    "Plain AR/ARIMA forecasts flatten out quickly because they only look a few steps "
    "back. NFL interest needs the seasonal part (**SARIMA**), and even then, always "
    "check that the model really beats a simple baseline.",
)

st.markdown("---")
st.caption(
    "Validation mode uses a portion of historical data for accuracy checking. Future forecasts are hidden in this mode.",
)
