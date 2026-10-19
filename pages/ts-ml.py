import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from pages.utils.ts import forecast_metrics, load_nfl_trends, resample_trends
from pages.utils.ts_models import (
    ML_MODELS,
    build_features,
    fit_ml,
    make_ml_model,
    ml_recursive_forecast,
)
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="ML Forecasting NFL Playground")
apply_base_css("blue")

YEAR = 52  # weekly steps per year
PREVIEW_ROWS = 8


def feature_importance(model, model_name, feats):
    """Tree importances, or |coefficient| x feature spread for linear models."""
    if model_name == "Linear Regression":
        values = np.abs(model.coef_) * feats.std().to_numpy()
        values = values / values.sum()
    else:
        values = model.feature_importances_
    return pd.DataFrame({"Feature": feats.columns, "Importance": values})


# Only arrays/frames are cached; the fitted model is dropped after each run.
@st.cache_data(max_entries=16, show_spinner="Training and forecasting...")
def run_ml(model_name, dates, y, steps, is_validation, feature_cfg):
    cfg = dict(feature_cfg)
    n_train = len(y) - steps if is_validation else len(y)
    train_dates, train_y = dates[:n_train], y[:n_train]
    future_dates = (
        dates[n_train:]
        if is_validation
        else pd.date_range(dates[-1], periods=steps + 1, freq="W")[1:]
    )

    model, _ = fit_ml(model_name, train_dates, train_y, **cfg)
    forecast = ml_recursive_forecast(model, train_dates, train_y, future_dates, **cfg)

    feats = build_features(train_dates, train_y, **cfg)
    complete = feats.notna().all(axis=1).to_numpy()
    importance = feature_importance(model, model_name, feats[complete])
    preview = feats.tail(PREVIEW_ROWS).assign(y=train_y[-PREVIEW_ROWS:])
    preview.index = pd.to_datetime(train_dates[-PREVIEW_ROWS:]).strftime("%Y-%m-%d")

    leakage = None
    if is_validation:
        all_feats = build_features(dates, y, **cfg)
        ok = all_feats.notna().all(axis=1).to_numpy()
        x_all, y_all = all_feats[ok], y[ok]

        # Wrong: shuffled split lets the model train on weeks *after* the test weeks
        x_tr, x_te, y_tr, y_te = train_test_split(
            x_all,
            y_all,
            test_size=steps,
            shuffle=True,
            random_state=42,
        )
        random_mae = forecast_metrics(
            y_te,
            make_ml_model(model_name).fit(x_tr, y_tr).predict(x_te),
        )["MAE"]

        # Honest split, but every test week still sees the *true* previous weeks
        one_step_mae = forecast_metrics(
            y_all[-steps:],
            make_ml_model(model_name).fit(x_all[:-steps], y_all[:-steps]).predict(
                x_all[-steps:],
            ),
        )["MAE"]
        leakage = {"random": random_mae, "one_step": one_step_mae}

    return np.asarray(forecast), future_dates, importance, preview, leakage


# --- Sidebar ---
with st.sidebar:
    st.title("🤖 ML Forecast Configuration")
    advanced = advanced_mode()

    model_name = st.radio("Model", ML_MODELS)
    st.caption("Data: weekly averages (daily data would make every step 7× slower).")

    st.markdown("---")
    st.subheader("1. Mode & Horizon")
    validation_mode = st.toggle(
        "Validation Mode (Backtest)",
        value=True,
        help=term("backtest"),
    )
    if validation_mode:
        periods = YEAR
        st.info("Testing on the final 52 weeks.")
    else:
        periods = st.slider("Weeks to Forecast", 1, 2 * YEAR, YEAR, help=term("horizon"))

    st.markdown("---")
    st.subheader("2. Features")
    st.caption("Each switch adds columns to the table the model learns from.")
    use_recent = st.checkbox("Last 2 weeks (lag 1, lag 2)", value=True)
    use_last_year = st.checkbox("Same week last year (lag 52)", value=True)
    use_rolling = st.checkbox("4-week rolling average", value=True)
    use_calendar = st.checkbox("Calendar (month, week of year)", value=True)
    use_nfl = st.checkbox(
        "NFL season phase",
        value=True,
        help="Flags for preseason / regular season / postseason, taken from the "
        "official NFL calendar. Known in advance, so usable for the future too.",
    )

    lags = [1, 2] * use_recent + [YEAR] * use_last_year
    rolling = [4] * use_rolling
    if advanced:
        lags = st.multiselect(
            "Custom lags (weeks)",
            [1, 2, 3, 4, 8, 13, 26, 52],
            default=lags,
            help=term("lag"),
        )
        rolling = st.multiselect(
            "Rolling-average windows (weeks)",
            [2, 4, 8, 13, 26],
            default=rolling,
        )

    st.markdown("---")
    view_mode = st.radio("Display Window", ["Full History", "Last 3 Years"])

if not (lags or rolling or use_calendar or use_nfl):
    st.warning("Select at least one feature in the sidebar.")
    st.stop()

feature_cfg = (
    ("lags", tuple(sorted(set(lags)))),
    ("rolling", tuple(sorted(set(rolling)))),
    ("calendar", use_calendar),
    ("nfl", use_nfl),
)

df = resample_trends(load_nfl_trends(), "Weekly")
dates, y = df["ds"].to_numpy(), df["y"].to_numpy()

st.title(f"🤖 {model_name} Forecast")
page_intro(
    "Classic machine-learning models don't understand time. The trick is to turn the "
    "series into a **table**: each row is one week, the columns are *features* such "
    "as last week's value or the NFL season phase, and the model learns to predict "
    "this week's value `y` from them.",
    [
        "Open *Step 1* below and look at the feature table the model learns from.",
        "Untick **NFL season phase** and **Calendar**. How much worse does the "
        "forecast get?",
        "Open *Why not a random split?* and compare the three error numbers.",
    ],
)

forecast_vals, future_dates, importance, preview, leakage = run_ml(
    model_name,
    dates,
    y,
    periods,
    validation_mode,
    feature_cfg,
)

# --- Main UI ---

with st.expander("Step 1: From a time series to a table", expanded=True):
    st.dataframe(preview.style.format(precision=2), width="stretch")
    st.caption(
        "The last rows of the training table. `lag_1` is the previous week's value, "
        "`lag_52` the same week one year earlier. Every feature only uses information "
        "that was available *before* the week it describes.",
    )

m1, m2, m3 = st.columns(3)
if validation_mode:
    scores = forecast_metrics(y[-periods:], forecast_vals)
    with m1:
        metric_card("Mean Absolute Error (MAE)", f"{scores['MAE']:.2f}")
    with m2:
        metric_card("Root Mean Sq. Error (RMSE)", f"{scores['RMSE']:.2f}")
else:
    with m1:
        metric_card("Forecast Horizon", f"{periods} weeks")
    with m2:
        metric_card("Avg Predicted Value", f"{np.mean(forecast_vals):.1f}")
with m3:
    metric_card("Features Used", f"{len(importance)}")

st.markdown("<br>", unsafe_allow_html=True)

# --- Forecast chart ---
n_train = len(y) - periods if validation_mode else len(y)
parts = [
    pd.DataFrame({"ds": dates[:n_train], "y": y[:n_train], "Type": "Actual"}),
    pd.DataFrame({"ds": future_dates, "y": forecast_vals, "Type": "Forecast"}),
]
if validation_mode:
    parts.append(
        pd.DataFrame({"ds": dates[-periods:], "y": y[-periods:], "Type": "Actual (Test)"}),
    )
plot_df = pd.concat(parts, ignore_index=True)
if view_mode == "Last 3 Years":
    plot_df = plot_df[plot_df["ds"] >= plot_df["ds"].max() - pd.DateOffset(years=3)]

color_map = {"Actual": "#94a3b8", "Forecast": "#60a5fa", "Actual (Test)": "#f8fafc"}
st.subheader("📅 Actual vs. Forecast")
st.altair_chart(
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
    .interactive(),
    width="stretch",
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("🔑 Which features matter?")
    st.altair_chart(
        alt.Chart(importance)
        .mark_bar(color="#60a5fa")
        .encode(
            x=alt.X("Importance:Q", axis=alt.Axis(format=".0%")),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance", format=".1%")],
        )
        .properties(height=280),
        width="stretch",
    )
    st.caption(
        "Share of the model's decisions driven by each feature. For Linear Regression: "
        "size of the coefficient times the spread of the feature.",
    )

with c2:
    st.subheader("🔁 How the forecast is built")
    st.markdown(
        "The model only knows how to predict **one week ahead**. To forecast a whole "
        "year, it predicts next week, then uses that *prediction* as `lag_1` for the "
        "week after, and so on. This is a **recursive** forecast: errors can pile up "
        "because later weeks are built on earlier guesses.\n\n"
        "The alternative is a **direct** forecast: train a separate model for each "
        "horizon (1 week ahead, 2 weeks ahead, ...). That avoids error pile-up but "
        "needs many models.",
    )

if leakage:
    with st.expander("🚨 Why not a random train/test split?", expanded=False):
        l1, l2, l3 = st.columns(3)
        with l1:
            metric_card("Random split (wrong)", f"{leakage['random']:.2f}")
        with l2:
            metric_card("Time split, true lags", f"{leakage['one_step']:.2f}")
        with l3:
            metric_card("Real forecast (recursive)", f"{scores['MAE']:.2f}")
        st.markdown(
            "All three numbers are the MAE on 52 test weeks.\n\n"
            "1. **Random split:** the test weeks are scattered through the history, so "
            "the model trains on the weeks right *after* them. That is peeking into "
            "the future, and it makes the error look small. This is **data leakage**.\n"
            "2. **Time split, true lags:** only the past is used for training, but "
            "each test week still gets the *real* value of the week before. That only "
            "works if you forecast one week at a time.\n"
            "3. **Real forecast:** the honest number for predicting a whole year "
            "ahead, where the model has to rely on its own earlier predictions.",
        )

takeaway(
    "Machine learning can forecast time series once you turn them into a table of "
    "features. Domain features like the NFL season phase can add useful signal, and "
    "the split must always respect time: a random split leaks the future and makes a "
    "model look much better than it really is.",
)
