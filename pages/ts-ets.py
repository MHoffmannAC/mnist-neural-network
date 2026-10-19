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
from pages.utils.ts_models import ETS_MODELS, fit_ets
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="Exponential Smoothing NFL Playground")
apply_base_css("green")

WEIGHT_BARS = 20  # past observations shown in the "memory" chart


@st.cache_data(max_entries=16, show_spinner="Fitting exponential smoothing...")
def run_ets(y, steps, is_validation, trend, seasonal, m, damped, alpha, beta, gamma):
    train = y[:-steps] if is_validation else y
    res = fit_ets(
        train,
        trend,
        seasonal,
        m,
        damped=damped,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )

    def param(name):
        val = res.params.get(name)
        return None if val is None or np.isnan(val) else float(val)

    params = {
        "alpha": param("smoothing_level"),
        "beta": param("smoothing_trend"),
        "gamma": param("smoothing_seasonal"),
        "phi": param("damping_trend"),
    }
    return np.asarray(res.forecast(steps)), np.asarray(res.fittedvalues), params


# --- Sidebar ---
with st.sidebar:
    st.title("🌊 Smoothing Configuration")
    advanced = advanced_mode()

    model_name = st.radio(
        "Model",
        list(ETS_MODELS),
        help="Each step adds one component: level → + trend → + seasonality.",
    )
    trend, seasonal = ETS_MODELS[model_name]

    st.markdown("---")
    st.subheader("1. Data Resolution")
    resample_freq = st.selectbox(
        "Time Resolution",
        ["Weekly", "Monthly"],
        help=term("resolution"),
    )
    st.caption("Daily data is left out: a 365-day season makes fitting very slow.")
    yearly_period = PERIOD_MAP[resample_freq]

    st.markdown("---")
    st.subheader("2. Mode & Horizon")
    validation_mode = st.toggle(
        "Validation Mode (Backtest)",
        value=True,
        help=term("backtest"),
    )
    if validation_mode:
        periods = yearly_period
        st.info(f"Testing on the final {periods} {resample_freq.lower()} steps.")
    else:
        periods = st.slider(
            f"{resample_freq} Steps to Forecast",
            1,
            2 * yearly_period,
            yearly_period,
            help=term("horizon"),
        )

    st.markdown("---")
    st.subheader("3. Smoothing Weights")
    auto_weights = st.toggle(
        "Let the model find the best weights",
        value=True,
        help="The model tries many weights and keeps the ones with the smallest "
        "errors on the training data.",
    )
    alpha = beta = gamma = None
    if not auto_weights:
        alpha = st.slider(
            "α (level)",
            0.01,
            1.0,
            0.3,
            help="How fast the level reacts to new data. High = short memory.",
        )
        if trend:
            beta = st.slider(
                "β (trend)",
                0.0,
                1.0,
                0.05,
                help="How fast the trend estimate reacts to changes in direction.",
            )
        if seasonal:
            gamma = st.slider(
                "γ (season)",
                0.0,
                1.0,
                0.3,
                help="How fast the seasonal pattern adapts to the latest season.",
            )

    damped = False
    seasonal_m = yearly_period
    if advanced:
        st.markdown("---")
        st.subheader("4. Advanced")
        if trend:
            damped = st.checkbox(
                "Damped trend",
                help="Let the trend fade out over the horizon instead of growing "
                "forever. Often more realistic for long forecasts.",
            )
        if seasonal:
            seasonal = st.radio(
                "Seasonality type",
                ["add", "mul"],
                format_func={"add": "Additive", "mul": "Multiplicative"}.get,
                help="Multiplicative: the seasonal swing grows when the level grows.",
            )
            seasonal_m = st.number_input(
                "Seasonal period (m)",
                min_value=2,
                value=yearly_period,
                help=term("seasonal_period"),
            )

    st.markdown("---")
    view_mode = st.radio("Display Window", ["Full History", "Last 3 Years"])

# --- Model ---
df = resample_trends(load_nfl_trends(), resample_freq)
y = df["y"].to_numpy()

if seasonal and len(y) - (periods if validation_mode else 0) < 2 * seasonal_m:
    st.error("Holt-Winters needs at least two full seasons of training data.")
    st.stop()

st.title(f"🌊 {model_name}")
page_intro(
    "Exponential smoothing forecasts with a **weighted average of the past**: the "
    "newest observation counts most, and older ones fade out step by step. Holt adds "
    "a **trend**, Holt-Winters adds a repeating **season** on top.",
    [
        "Start with **Simple (SES)**: the forecast is flat, because the model only "
        "tracks the current level.",
        "Turn off *Let the model find the best weights* and move **α**. Watch the "
        "memory chart: high α forgets the past quickly.",
        "Switch to **Holt-Winters** and compare its MAE with the Seasonal Naive "
        "baseline.",
    ],
)

forecast_vals, fitted_vals, params = run_ets(
    y,
    periods,
    validation_mode,
    trend,
    seasonal,
    int(seasonal_m),
    damped,
    alpha,
    beta,
    gamma,
)

# --- Main UI ---

m1, m2, m3 = st.columns(3)
if validation_mode:
    scores = forecast_metrics(y[-periods:], forecast_vals)
    with m1:
        metric_card("Mean Absolute Error (MAE)", f"{scores['MAE']:.2f}")
    with m2:
        metric_card("Root Mean Sq. Error (RMSE)", f"{scores['RMSE']:.2f}")
else:
    with m1:
        metric_card("Forecast Horizon", f"{periods} {resample_freq.lower()} steps")
    with m2:
        metric_card("Avg Predicted Value", f"{np.mean(forecast_vals):.1f}")
with m3:
    weights = ", ".join(
        f"{sym}={params[key]:.2f}"
        for sym, key in (("α", "alpha"), ("β", "beta"), ("γ", "gamma"))
        if params[key] is not None
    )
    metric_card("Smoothing Weights", weights, value_style="font-size: 1.3rem;")

st.markdown("<br>", unsafe_allow_html=True)

# --- Forecast chart ---
n_train = len(y) - periods if validation_mode else len(y)
future_dates = (
    df["ds"].iloc[-periods:]
    if validation_mode
    else pd.date_range(
        df["ds"].iloc[-1],
        periods=periods + 1,
        freq=FREQ_MAP[resample_freq],
    )[1:]
)

parts = [
    pd.DataFrame({"ds": df["ds"].iloc[:n_train], "y": y[:n_train], "Type": "Actual"}),
    pd.DataFrame(
        {"ds": df["ds"].iloc[:n_train], "y": fitted_vals, "Type": "Fitted (1 step ahead)"},
    ),
    pd.DataFrame({"ds": future_dates, "y": forecast_vals, "Type": "Forecast"}),
]
if validation_mode:
    parts.append(
        pd.DataFrame(
            {"ds": df["ds"].iloc[-periods:], "y": y[-periods:], "Type": "Actual (Test)"},
        ),
    )
plot_df = pd.concat(parts, ignore_index=True)
if view_mode == "Last 3 Years":
    plot_df = plot_df[plot_df["ds"] >= plot_df["ds"].max() - pd.DateOffset(years=3)]

color_map = {
    "Actual": "#94a3b8",
    "Fitted (1 step ahead)": "#34d399",
    "Forecast": "#f87171",
    "Actual (Test)": "#f8fafc",
}
chart = (
    alt.Chart(plot_df)
    .mark_line()
    .encode(
        x=alt.X("ds:T", title="Date"),
        y=alt.Y("y:Q", title="Interest Score (Mean)"),
        color=alt.Color(
            "Type:N",
            scale=alt.Scale(domain=list(color_map), range=list(color_map.values())),
            legend=alt.Legend(title="Series", orient="bottom"),
        ),
        strokeDash=alt.condition(
            alt.datum.Type == "Forecast",
            alt.value([5, 5]),
            alt.value([1, 0]),
        ),
        tooltip=[
            alt.Tooltip("ds:T", title="Date"),
            alt.Tooltip("y:Q", title="Score", format=".1f"),
            "Type:N",
        ],
    )
    .properties(height=420)
    .interactive()
)
st.subheader("📅 Actual vs. Smoothed vs. Forecast")
st.altair_chart(chart, width="stretch")

# --- Memory chart & explanation ---
c1, c2 = st.columns(2)
with c1:
    st.subheader("🧠 How much does the past count?")
    a = params["alpha"]
    weight_df = pd.DataFrame(
        {
            "Steps ago": np.arange(WEIGHT_BARS),
            "Weight": a * (1 - a) ** np.arange(WEIGHT_BARS),
        },
    )
    st.altair_chart(
        alt.Chart(weight_df)
        .mark_bar(color="#34d399")
        .encode(
            x=alt.X("Steps ago:O", title="Observation (0 = most recent)"),
            y=alt.Y("Weight:Q", axis=alt.Axis(format=".0%")),
            tooltip=["Steps ago", alt.Tooltip("Weight", format=".1%")],
        )
        .properties(height=260),
        width="stretch",
    )
    st.caption(
        f"With α = {a:.2f}, the most recent value gets {a:.0%} of the weight, the one "
        f"before {a * (1 - a):.0%}, and so on. The weights shrink exponentially, hence "
        "the name.",
    )

with c2:
    st.subheader("📐 The update rules")
    st.write("**Level** $\\ell_t$: blend the newest value with what we expected")
    if not trend:
        st.latex(r"\ell_t = \alpha\, y_t + (1-\alpha)\,\ell_{t-1}")
    elif not seasonal:
        st.latex(r"\ell_t = \alpha\, y_t + (1-\alpha)(\ell_{t-1} + b_{t-1})")
    else:
        st.latex(
            r"\ell_t = \alpha\,(y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + b_{t-1})",
        )
    if trend:
        st.write("**Trend** $b_t$: blend the newest change in level with the old trend")
        st.latex(r"b_t = \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\, b_{t-1}")
    if seasonal:
        st.write("**Season** $s_t$: update the value for this point in the cycle")
        st.latex(
            r"s_t = \gamma\,(y_t - \ell_{t-1} - b_{t-1}) + (1-\gamma)\, s_{t-m}",
        )
        if seasonal == "mul":
            st.caption("Multiplicative version: divide by the season instead of subtracting.")
    if params["phi"] is not None:
        st.caption(f"Damping factor φ = {params['phi']:.2f} shrinks the trend each step.")

takeaway(
    "Exponential smoothing is a weighted memory of the past. Each component you add "
    "(trend, season) needs its own weight, and only the seasonal version can follow "
    "the NFL calendar, just like Seasonal Naive, but with smoother, adaptive patterns.",
)
