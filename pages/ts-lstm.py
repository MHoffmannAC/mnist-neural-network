import gc
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages.utils.ts import forecast_metrics, load_nfl_trends, resample_trends
from pages.utils.ts_models import (
    MinMaxScaler1D,
    baseline_forecast,
    build_lstm,
    lstm_recursive_forecast,
    make_windows,
)
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="LSTM NFL Playground")
apply_base_css("purple")

TEST_WEEKS = 52


def reset_training(window, units, lr):
    """Replace the model (freeing the old one) and clear the training history."""
    st.session_state.pop("lstm_model", None)
    gc.collect()
    st.session_state.lstm_model = build_lstm(window, units, lr)
    st.session_state.lstm_epoch = 0
    st.session_state.lstm_history = {"loss": [], "val_loss": []}
    st.session_state.lstm_training = False


# --- Data ---
df = resample_trends(load_nfl_trends(), "Weekly")
dates, y = df["ds"].to_numpy(), df["y"].to_numpy()
train_y, test_y = y[:-TEST_WEEKS], y[-TEST_WEEKS:]
scaler = MinMaxScaler1D(train_y)  # fitted on training weeks only
scaled = scaler.transform(y)

# --- Sidebar ---
with st.sidebar:
    st.title("🔁 LSTM Configuration")
    advanced = advanced_mode()

    st.subheader("1. Input Window")
    window = st.slider(
        "Weeks the network sees",
        4,
        104,
        52,
        help="Length of each input sequence. 52 weeks = one full NFL year.",
    )

    st.subheader("2. Network & Training")
    units = st.slider(
        "LSTM units (memory cells)",
        2,
        32,
        16,
        help=term("neuron"),
    )
    lr = st.selectbox(
        "Learning Rate",
        [0.001, 0.01, 0.05],
        index=1,
        help=term("learning_rate"),
    )
    max_epochs = st.number_input(
        "Max Epochs",
        min_value=1,
        max_value=300,
        value=60,
        help=term("epoch"),
    )
    update_every = 5
    if advanced:
        update_every = st.selectbox("Update charts every N epochs", [1, 5, 10, 20], 1)

    config = {"window": window, "units": units, "lr": lr}
    if st.session_state.get("lstm_config") != config:
        st.session_state.lstm_config = config
        reset_training(window, units, lr)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        label = "⏸ Pause" if st.session_state.lstm_training else "Train / Resume"
        if st.button(label) and st.session_state.lstm_epoch < max_epochs:
            st.session_state.lstm_training = not st.session_state.lstm_training
            st.rerun()
    with c2:
        if st.button("Reset Model"):
            reset_training(window, units, lr)
            st.rerun()

# Training windows end before the test period; validation windows predict each
# test week from the *true* previous weeks (one step ahead).
x_train, y_train = make_windows(scaled[: len(train_y)], window)
x_all, y_all = make_windows(scaled, window)
x_val, y_val = x_all[-TEST_WEEKS:], y_all[-TEST_WEEKS:]

# --- Main UI ---
st.title("🔁 LSTM Forecast")
st.markdown(
    f"**Epoch:** `{st.session_state.lstm_epoch} / {max_epochs}` | Status: "
    f"{'🟢 Training...' if st.session_state.lstm_training else '🟡 Paused / Idle'}",
)
page_intro(
    "An LSTM is a neural network built for **sequences**. It reads the last weeks one "
    "by one, keeps a small *memory* of what it has seen, and predicts the next week. "
    "To learn, it is shown thousands of examples cut out of the history: *these "
    "weeks in → the next week out*.",
    [
        "Look at *Step 1* to see how one training example is cut out of the series.",
        "Press **Train / Resume** and watch both loss curves fall.",
        "Shrink the window to 8 weeks and retrain. Can the network still predict the "
        "season if it only sees two months?",
    ],
)

with st.expander("Step 1: Turning the series into training examples", expanded=True):
    example = st.slider(
        "Example",
        0,
        len(x_train) - 1,
        len(x_train) - 1,
        help="Each example is one input window plus the week right after it.",
    )
    ex_df = pd.DataFrame({"ds": dates, "y": y, "Role": "Not used"})
    ex_df.loc[example : example + window - 1, "Role"] = "Input window"
    ex_df.loc[example + window, "Role"] = "Target (next week)"
    lo, hi = max(0, example - window), min(len(y), example + 2 * window)
    roles = {"Not used": "#475569", "Input window": "#a78bfa", "Target (next week)": "#f87171"}
    st.altair_chart(
        alt.Chart(ex_df.iloc[lo:hi])
        .mark_circle(size=40)
        .encode(
            x=alt.X("ds:T", title="Date"),
            y=alt.Y("y:Q", title="Interest Score"),
            color=alt.Color(
                "Role:N",
                scale=alt.Scale(domain=list(roles), range=list(roles.values())),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[alt.Tooltip("ds:T", title="Week"), alt.Tooltip("y:Q", format=".1f"), "Role"],
        )
        .properties(height=220),
        width="stretch",
    )
    st.caption(
        f"The training data contains {len(x_train)} such examples. Values are scaled "
        "to 0–1 using the training weeks only, so no information leaks from the test year.",
    )

# --- Results ---
model = st.session_state.lstm_model
history = st.session_state.lstm_history
seasonal_naive = baseline_forecast(train_y, TEST_WEEKS, "Seasonal Naive", m=52)
sn_mae = forecast_metrics(test_y, seasonal_naive)["MAE"]

if st.session_state.lstm_epoch == 0:
    st.info("Press **Train / Resume** in the sidebar to start training.")
else:
    forecast = scaler.inverse(
        lstm_recursive_forecast(model, scaled[len(train_y) - window : len(train_y)], TEST_WEEKS),
    )
    one_step = scaler.inverse(np.asarray(model(x_val, training=False))[:, 0])
    lstm_mae = forecast_metrics(test_y, forecast)["MAE"]

    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("MAE: 52-week forecast", f"{lstm_mae:.2f}")
    with m2:
        metric_card("MAE: one week ahead", f"{forecast_metrics(test_y, one_step)['MAE']:.2f}")
    with m3:
        metric_card("MAE: Seasonal Naive", f"{sn_mae:.2f}")
    st.caption(
        "*52-week forecast*: the network feeds its own predictions back in (recursive). "
        "*One week ahead*: it always gets the true previous weeks, which is easier.",
    )

    plot_df = pd.concat(
        [
            pd.DataFrame({"ds": dates[-3 * 52 :], "y": y[-3 * 52 :], "Type": "Actual"}),
            pd.DataFrame({"ds": dates[-TEST_WEEKS:], "y": forecast, "Type": "LSTM forecast"}),
            pd.DataFrame(
                {"ds": dates[-TEST_WEEKS:], "y": seasonal_naive, "Type": "Seasonal Naive"},
            ),
        ],
        ignore_index=True,
    )
    colors = {"Actual": "#94a3b8", "LSTM forecast": "#a78bfa", "Seasonal Naive": "#f59e0b"}
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("📅 Last 3 years and the test-year forecast")
        st.altair_chart(
            alt.Chart(plot_df)
            .mark_line()
            .encode(
                x=alt.X("ds:T", title="Date"),
                y=alt.Y("y:Q", title="Interest Score (Mean)"),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[alt.Tooltip("ds:T"), alt.Tooltip("y:Q", format=".1f"), "Type"],
            )
            .properties(height=320),
            width="stretch",
        )
    with c2:
        st.subheader("📉 Loss")
        loss_df = pd.DataFrame(
            {
                "Epoch": np.tile(np.arange(1, len(history["loss"]) + 1), 2),
                "Loss": history["loss"] + history["val_loss"],
                "Set": ["Training"] * len(history["loss"])
                + ["Validation"] * len(history["val_loss"]),
            },
        )
        st.altair_chart(
            alt.Chart(loss_df)
            .mark_line()
            .encode(
                x="Epoch:Q",
                y=alt.Y("Loss:Q", scale=alt.Scale(type="log"), title="MSE (scaled)"),
                color=alt.Color(
                    "Set:N",
                    scale=alt.Scale(range=["#a78bfa", "#f8fafc"]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
            )
            .properties(height=320),
            width="stretch",
        )
        st.caption(term("overfitting"))

takeaway(
    "An LSTM learns patterns from sequences on its own, but it needs lots of data and "
    "careful tuning. On a single, strongly seasonal series like this one, simple "
    "models are often just as good, so always compare against a baseline.",
)

# --- Training loop (runs a few epochs per rerun so the UI stays responsive) ---
if st.session_state.lstm_training:
    if st.session_state.lstm_epoch < max_epochs:
        target = min(st.session_state.lstm_epoch + update_every, max_epochs)
        hist = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=target,
            initial_epoch=st.session_state.lstm_epoch,
            batch_size=32,
            verbose=0,
        )
        st.session_state.lstm_epoch = target
        history["loss"].extend(hist.history["loss"])
        history["val_loss"].extend(hist.history["val_loss"])
        time.sleep(0.05)
    else:
        st.session_state.lstm_training = False
    st.rerun()
