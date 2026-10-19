import altair as alt
import pandas as pd
import streamlit as st

from pages.utils.ts import forecast_metrics, load_nfl_trends, resample_trends
from pages.utils.ts_models import (
    baseline_forecast,
    ets_forecast,
    lstm_forecast,
    ml_forecast,
    prophet_forecast,
    sarima_forecast,
)
from pages.utils.ui import apply_base_css, page_intro, takeaway

st.set_page_config(layout="wide", page_title="Time Series Leaderboard")
apply_base_css("amber")

REFERENCE = "Seasonal Naive"

# name -> (group, on by default, short description)
MODELS = {
    "Naive": ("Baseline", True, "Repeat the last week"),
    "Seasonal Naive": ("Baseline", True, "Repeat the same week last year"),
    "Trend Naive (Drift)": ("Baseline", True, "Last week plus the average slope"),
    "Holt-Winters": ("Smoothing", True, "Exponential smoothing with trend and season"),
    "SARIMA (1,0,0)(0,1,1,52)": ("Statistical", True, "Seasonal ARIMA"),
    "Prophet + NFL events": ("Statistical", True, "Trend + yearly season + Super Bowl/Draft"),
    "Random Forest (lags + NFL phase)": ("Machine Learning", True, "Feature table, recursive"),
    "LSTM": ("Deep Learning", False, "Recurrent network; loads TensorFlow (slow)"),
}


# One cache entry per model and holdout: toggling a model only computes that model.
@st.cache_data(max_entries=48, show_spinner=False)
def leaderboard_forecast(name, holdout):
    df = resample_trends(load_nfl_trends(), "Weekly")
    train, test = df.iloc[:-holdout], df.iloc[-holdout:]
    if name in ("Naive", "Seasonal Naive", "Trend Naive (Drift)"):
        return baseline_forecast(train["y"], holdout, name, m=52)
    if name == "Holt-Winters":
        return ets_forecast(train["y"], holdout)
    if name.startswith("SARIMA"):
        return sarima_forecast(train["y"], holdout)
    if name.startswith("Prophet"):
        return prophet_forecast(train["ds"], train["y"], test["ds"])
    if name.startswith("Random Forest"):
        return ml_forecast("Random Forest", train["ds"], train["y"], test["ds"])
    return lstm_forecast(train["y"].to_numpy(), holdout)


# --- Sidebar ---
with st.sidebar:
    st.title("🏆 Leaderboard Setup")
    holdout = st.select_slider(
        "Test period (weeks)",
        options=[26, 52, 104],
        value=52,
        help="Every model is trained on the weeks before this period and forecasts "
        "all of it in one go.",
    )
    st.markdown("---")
    st.subheader("Contestants")
    selected = []
    for group in dict.fromkeys(g for g, _, _ in MODELS.values()):
        st.caption(group)
        for name, (g, default, desc) in MODELS.items():
            if g == group and st.checkbox(name, value=default, help=desc):
                selected.append(name)

# --- Main UI ---
st.title("🏆 Time Series Leaderboard")
page_intro(
    "Every model gets the **same** weekly data, the **same** training period and has "
    "to forecast the **same** test period. Only then is a comparison fair. The "
    "Seasonal Naive baseline is the bar to beat.",
    [
        "Check which model wins. Is it the most complex one?",
        "Change the test period to 26 or 104 weeks. Does the ranking change?",
        "Tick **LSTM** (it takes a few seconds) and see where deep learning lands.",
    ],
)

if REFERENCE not in selected:
    selected.insert(0, REFERENCE)
    st.caption("Seasonal Naive is always included as the reference.")

df = resample_trends(load_nfl_trends(), "Weekly")
test = df.iloc[-holdout:]
forecasts = {}
progress = st.progress(0.0)
for i, name in enumerate(selected):
    progress.progress(i / len(selected), text=f"Forecasting with {name}...")
    forecasts[name] = leaderboard_forecast(name, holdout)
progress.empty()

ref_mae = forecast_metrics(test["y"], forecasts[REFERENCE])["MAE"]
board = pd.DataFrame(
    [
        {
            "Model": name,
            "Type": MODELS[name][0],
            **forecast_metrics(test["y"], preds),
        }
        for name, preds in forecasts.items()
    ],
).sort_values("MAE", ignore_index=True)
board["Beats Seasonal Naive?"] = board.apply(
    lambda r: "—" if r["Model"] == REFERENCE else ("✅" if r["MAE"] < ref_mae else "❌"),
    axis=1,
)
board.index += 1

winner = board.iloc[0]
st.success(
    f"🥇 **{winner['Model']}** has the lowest error (MAE {winner['MAE']:.2f}) over the "
    f"last {holdout} weeks.",
)

c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("📋 Ranking")
    st.dataframe(
        board.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE": "{:.1f}%"}),
        width="stretch",
    )
with c2:
    st.subheader("📊 MAE (lower is better)")
    bars = (
        alt.Chart(board)
        .mark_bar(color="#fbbf24")
        .encode(
            x=alt.X("MAE:Q"),
            y=alt.Y("Model:N", sort="x", title=None),
            tooltip=["Model", alt.Tooltip("MAE", format=".2f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"MAE": [ref_mae]}))
        .mark_rule(color="#f8fafc", strokeDash=[4, 4])
        .encode(x="MAE:Q")
    )
    st.altair_chart((bars + rule).properties(height=280), width="stretch")
    st.caption("Dashed line: Seasonal Naive.")

st.subheader("📅 Forecasts vs. what really happened")
shown = st.multiselect(
    "Models to draw",
    list(board["Model"]),
    default=list(board["Model"][:3]),
)
history = df.iloc[-(holdout + 104) :]
lines = [pd.DataFrame({"ds": history["ds"], "y": history["y"], "Series": "Actual"})]
lines += [
    pd.DataFrame({"ds": test["ds"], "y": forecasts[name], "Series": name}) for name in shown
]
st.altair_chart(
    alt.Chart(pd.concat(lines, ignore_index=True))
    .mark_line()
    .encode(
        x=alt.X("ds:T", title="Date"),
        y=alt.Y("y:Q", title="Interest Score (Mean)"),
        color=alt.Color("Series:N", legend=alt.Legend(orient="bottom", title=None)),
        strokeDash=alt.condition(
            alt.datum.Series == "Actual",
            alt.value([1, 0]),
            alt.value([5, 3]),
        ),
        tooltip=[alt.Tooltip("ds:T"), alt.Tooltip("y:Q", format=".1f"), "Series"],
    )
    .properties(height=380)
    .interactive(),
    width="stretch",
)

st.info(
    "This ranking comes from **one** test period. A model can win by luck, so check "
    "the result on many periods with cross-validation before trusting it.",
)
st.page_link(
    "pages/ts-validation.py",
    label="Go to Cross Validation",
    icon=":material/fact_check:",
)

takeaway(
    "More complex is not automatically better. A model is only worth its complexity "
    "if it clearly beats the simple baseline on the same, fair test.",
)
