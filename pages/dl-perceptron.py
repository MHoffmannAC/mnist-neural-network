import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages.utils.ml import generate_ml_data
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    preset_buttons,
    takeaway,
    term,
    toggle,
)

st.set_page_config(layout="wide", page_title="Gradient Descent Playground")
apply_base_css("blue")

# Role pairs: (class 0, class 1)
ROLE_PAIRS = {
    "Slot WR vs. Tight End (overlapping)": ("Slot WR", "Tight End"),
    "Outside WR vs. RB (Pure) (easy)": ("Outside WR", "RB (Pure)"),
    "RB (Hybrid) vs. QB (Dual-Threat)": ("RB (Hybrid)", "QB (Dual-Threat)"),
}
COLORS = ("#60a5fa", "#fbbf24")
# Measured on the standardised data with full-batch gradient descent:
# 0.001 barely moves in 100 steps, 1-5 converge smoothly, 50+ overshoot and bounce.
LEARNING_RATES = [0.001, 0.01, 0.1, 1.0, 5.0, 20.0, 50.0, 100.0]
MAX_STEPS = 2000  # keeps the path (and the charts) small


def sigmoid(z):
    # tanh form avoids overflow warnings for large |z| (big learning rates)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def bce_loss(x, y, w, b):
    """Binary cross-entropy, numerically stable."""
    z = x @ w + b
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def gradients(x, y, w, b):
    error = sigmoid(x @ w + b) - y
    return x.T @ error / len(y), float(error.mean())


# --- Sidebar ---
with st.sidebar:
    st.title("🎯 Single Neuron")
    advanced = advanced_mode()

    st.subheader("1. Data")
    pair_label = st.selectbox(
        "Which two roles should the neuron separate?",
        list(ROLE_PAIRS),
        key="pc_pair",
    )
    st.subheader("2. Gradient Descent")
    st.session_state.setdefault("pc_lr", 1.0)  # presets overwrite this key
    lr = st.select_slider(
        "Learning Rate",
        LEARNING_RATES,
        key="pc_lr",
        help=term("learning_rate"),
    )
    init_w = (-2.0, 2.0, 0.0)
    steps_per_frame = 1
    if advanced:
        st.subheader("3. Starting point")
        init_w = (
            st.slider("Initial w₁ (Rush)", -5.0, 5.0, -2.0, 0.5),
            st.slider("Initial w₂ (Rec)", -5.0, 5.0, 2.0, 0.5),
            st.slider("Initial bias b", -3.0, 3.0, 0.0, 0.5),
        )
        steps_per_frame = st.selectbox("Steps per frame when playing", [1, 2, 5, 10], 0)
    show_probs = st.checkbox(
        "Shade predicted probability",
        value=True,
        help="Background colour = how sure the neuron is about each class.",
    )

# --- Data (standardised so both features have mean 0 and spread 1) ---
roles = ROLE_PAIRS[pair_label]
df = generate_ml_data(list(roles))
raw = df[["Rush", "Rec"]].to_numpy()
mu, sd = raw.mean(axis=0), raw.std(axis=0)
X = (raw - mu) / sd
y = (df["True Role"] == roles[1]).to_numpy(dtype=float)


# --- Training state ---
def reset() -> None:
    w = np.array(init_w, dtype=float)
    st.session_state.pc_w = w
    st.session_state.pc_path = [(w[0], w[1], w[2], bce_loss(X, y, w[:2], w[2]))]
    st.session_state.pc_playing = False


def run_steps(n: int) -> None:
    w = st.session_state.pc_w.copy()
    path = st.session_state.pc_path
    for _ in range(min(n, MAX_STEPS + 1 - len(path))):
        grad_w, grad_b = gradients(X, y, w[:2], w[2])
        w[:2] -= lr * grad_w
        w[2] -= lr * grad_b
        path.append((w[0], w[1], w[2], bce_loss(X, y, w[:2], w[2])))
    st.session_state.pc_w = w
    if len(path) > MAX_STEPS:
        st.session_state.pc_playing = False


config = (pair_label, init_w)
reset_requested = st.session_state.pop("pc_reset_request", False)  # set by presets
if st.session_state.get("pc_config") != config or reset_requested:
    st.session_state.pc_config = config
    reset()

# --- Main UI ---
st.title("🎯 Gradient Descent: Training a Single Neuron")
page_intro(
    "The smallest possible neural network: **one neuron**. It looks at a player's "
    "rushing and receiving yards, multiplies each by a *weight*, adds a *bias* and "
    "squashes the result into a probability between 0 and 1. Training means nudging "
    "the weights, step by step, in the direction that lowers the error. That's "
    "**gradient descent**, the same idea that trains every deep network.",
    [
        "Press **1 step** a few times and watch the decision line turn and the red dot "
        "walk downhill on the loss surface.",
        "Click **🐢 LR too small**, then **▶ Play**: the neuron barely moves.",
        "Click **💥 LR too large** and play again: the steps overshoot the valley, "
        "and the loss jumps up instead of going down.",
        "Switch to the *easy* role pair: the classes can be perfectly separated, so "
        "the weights keep growing forever to become ever more confident.",
    ],
)

st.markdown("**Try this:**")
preset_buttons(
    {
        "🐢 LR too small (0.001)": {"pc_lr": 0.001, "pc_reset_request": True},
        "✅ LR just right (1)": {"pc_lr": 1.0, "pc_reset_request": True},
        "💥 LR too large (100)": {"pc_lr": 100.0, "pc_reset_request": True},
    },
)

b1, b2, b3, b4, b5 = st.columns(5)
b1.button("1 step", on_click=run_steps, args=(1,))
b2.button("10 steps", on_click=run_steps, args=(10,))
b3.button("100 steps", on_click=run_steps, args=(100,))
b4.button(
    "⏸ Pause" if st.session_state.pc_playing else "▶ Play",
    on_click=toggle,
    args=("pc_playing",),
)
b5.button("↺ Reset", on_click=reset)

w = st.session_state.pc_w
path = pd.DataFrame(st.session_state.pc_path, columns=["w1", "w2", "b", "Loss"])
path["Step"] = np.arange(len(path))
step_no = len(path) - 1
loss_now = path["Loss"].iloc[-1]
acc_now = float(np.mean((sigmoid(X @ w[:2] + w[2]) > 0.5) == y))  # noqa: PLR2004

m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("Step", f"{step_no}")
with m2:
    loss_color = (
        "color:#f87171;" if len(path) > 1 and loss_now > path["Loss"].iloc[-2] else ""
    )
    metric_card("Loss (cross-entropy)", f"{loss_now:.3f}", loss_color)
with m3:
    metric_card("Accuracy", f"{acc_now:.0%}")
with m4:
    metric_card("Learning Rate", f"{lr:g}")

# --- The neuron as a formula, with the current numbers ---
grad_w, grad_b = gradients(X, y, w[:2], w[2])
st.markdown("#### 🧮 What the neuron computes right now")
f1, f2 = st.columns(2)
with f1:
    st.latex(
        rf"z = \underbrace{{{w[0]:.2f}}}_{{w_1}} \cdot \text{{Rush}} "
        rf"+ \underbrace{{{w[1]:.2f}}}_{{w_2}} \cdot \text{{Rec}} "
        rf"+ \underbrace{{{w[2]:.2f}}}_{{b}}",
    )
    st.latex(
        rf"p(\text{{{roles[1]}}}) = \sigma(z) = \frac{{1}}{{1 + e^{{-z}}}}",
    )
    st.caption(
        "Rush and Rec are *standardised* (mean 0, spread 1). Raw yards are in the "
        "hundreds, which would make one weight's gradient huge and the other tiny, so "
        "no single learning rate would suit both.",
    )
with f2:
    st.latex(
        rf"\nabla = \left({grad_w[0]:.3f},\ {grad_w[1]:.3f},\ {grad_b:.3f}\right)",
    )
    st.latex(
        rf"w_{{\text{{new}}}} = w - \underbrace{{{lr:g}}}_{{\text{{LR}}}} \cdot \nabla",
    )
    st.caption(
        "The **gradient** ∇ points uphill: the direction in which the loss grows "
        "fastest. Gradient descent takes a step the other way. The **learning rate** "
        "sets how long that step is.",
    )

# --- Charts ---
col_data, col_surface = st.columns(2)

with col_data:
    st.markdown("#### 🏈 Players and the decision line")
    pad = 0.1 * (raw.max(axis=0) - raw.min(axis=0))
    lo, hi = raw.min(axis=0) - pad, raw.max(axis=0) + pad
    x_scale = alt.Scale(domain=[float(lo[0]), float(hi[0])], nice=False)
    y_scale = alt.Scale(domain=[float(lo[1]), float(hi[1])], nice=False)
    layers = []

    if show_probs:
        n_grid = 40
        gx = np.linspace(lo[0], hi[0], n_grid + 1)
        gy = np.linspace(lo[1], hi[1], n_grid + 1)
        cx, cy = np.meshgrid((gx[:-1] + gx[1:]) / 2, (gy[:-1] + gy[1:]) / 2)
        z_grid = ((cx - mu[0]) / sd[0]) * w[0] + ((cy - mu[1]) / sd[1]) * w[1] + w[2]
        ix, iy = np.meshgrid(np.arange(n_grid), np.arange(n_grid))
        shade = pd.DataFrame(
            {
                "x": gx[ix.ravel()],
                "x2": gx[ix.ravel() + 1],
                "y": gy[iy.ravel()],
                "y2": gy[iy.ravel() + 1],
                "p": sigmoid(z_grid).ravel(),
            },
        )
        layers.append(
            alt.Chart(shade)
            .mark_rect(opacity=0.25)
            .encode(
                x=alt.X("x:Q", scale=x_scale, title="Rushing yards"),
                x2="x2",
                y=alt.Y("y:Q", scale=y_scale, title="Receiving yards"),
                y2="y2",
                color=alt.Color(
                    "p:Q",
                    scale=alt.Scale(domain=[0, 1], range=list(COLORS)),
                    legend=None,
                ),
            ),
        )

    layers.append(
        alt.Chart(df)
        .mark_circle(size=60, opacity=0.9, stroke="#0f172a", strokeWidth=0.5)
        .encode(
            x=alt.X("Rush:Q", scale=x_scale, title="Rushing yards"),
            y=alt.Y("Rec:Q", scale=y_scale, title="Receiving yards"),
            color=alt.Color(
                "True Role:N",
                scale=alt.Scale(domain=list(roles), range=list(COLORS)),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "True Role",
                alt.Tooltip("Rush:Q", format=".0f"),
                alt.Tooltip("Rec:Q", format=".0f"),
            ],
        ),
    )

    # Decision line w1*z1 + w2*z2 + b = 0, drawn in raw yards
    if abs(w[0]) > 1e-9 or abs(w[1]) > 1e-9:
        if abs(w[1]) >= abs(w[0]):
            rush = np.linspace(lo[0], hi[0], 50)
            rec = mu[1] + sd[1] * (-(w[2] + w[0] * (rush - mu[0]) / sd[0]) / w[1])
        else:
            rec = np.linspace(lo[1], hi[1], 50)
            rush = mu[0] + sd[0] * (-(w[2] + w[1] * (rec - mu[1]) / sd[1]) / w[0])
        layers.append(
            alt.Chart(pd.DataFrame({"Rush": rush, "Rec": rec, "i": np.arange(50)}))
            .mark_line(color="#f8fafc", strokeWidth=2.5, strokeDash=[6, 4], clip=True)
            .encode(
                x=alt.X("Rush:Q", scale=x_scale),
                y=alt.Y("Rec:Q", scale=y_scale),
                order="i:Q",
            ),
        )
    st.altair_chart(alt.layer(*layers).properties(height=380), width="stretch")
    st.caption(
        "Dashed line: where the neuron is exactly 50/50 (z = 0). Players on the "
        f"blue side are predicted **{roles[0]}**, on the amber side **{roles[1]}**.",
    )

with col_surface:
    st.markdown("#### 🏔️ Loss surface and the descent path")
    # Grid over (w1, w2) with the bias fixed at its current value
    reach = max(4.0, float(np.abs(path[["w1", "w2"]].to_numpy()).max()) * 1.2)
    reach = min(reach, 60.0)
    n_grid = 40
    edges = np.linspace(-reach, reach, n_grid + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    g1, g2 = np.meshgrid(centres, centres)
    z_all = X @ np.vstack([g1.ravel(), g2.ravel()]) + w[2]  # (n_players, n_grid²)
    surface_loss = np.mean(np.logaddexp(0.0, z_all) - y[:, None] * z_all, axis=0)
    ix, iy = np.meshgrid(np.arange(n_grid), np.arange(n_grid))
    surface = pd.DataFrame(
        {
            "w1": edges[ix.ravel()],
            "w1_end": edges[ix.ravel() + 1],
            "w2": edges[iy.ravel()],
            "w2_end": edges[iy.ravel() + 1],
            "Loss": np.maximum(surface_loss, 1e-3),
        },
    )
    w_scale = alt.Scale(domain=[-reach, reach], nice=False)
    heat = (
        alt.Chart(surface)
        .mark_rect()
        .encode(
            x=alt.X("w1:Q", scale=w_scale, title="w₁ (weight on Rush)"),
            x2="w1_end",
            y=alt.Y("w2:Q", scale=w_scale, title="w₂ (weight on Rec)"),
            y2="w2_end",
            color=alt.Color(
                "Loss:Q",
                scale=alt.Scale(type="log", scheme="viridis", reverse=True),
                legend=alt.Legend(title="Loss", orient="right"),
            ),
            tooltip=[alt.Tooltip("Loss:Q", format=".3f")],
        )
    )
    visible = path[(path["w1"].abs() <= reach) & (path["w2"].abs() <= reach)]
    trail = (
        alt.Chart(visible)
        .mark_line(color="#f87171", strokeWidth=2, point=alt.OverlayMarkDef(size=12))
        .encode(
            x=alt.X("w1:Q", scale=w_scale),
            y=alt.Y("w2:Q", scale=w_scale),
            order="Step:Q",
        )
    )
    current = (
        alt.Chart(path.tail(1))
        .mark_point(color="#f87171", size=200, filled=True, stroke="#f8fafc")
        .encode(
            x=alt.X("w1:Q", scale=w_scale),
            y=alt.Y("w2:Q", scale=w_scale),
            tooltip=[
                "Step",
                alt.Tooltip("w1", format=".2f"),
                alt.Tooltip("w2", format=".2f"),
                alt.Tooltip("Loss", format=".3f"),
            ],
        )
    )
    st.altair_chart((heat + trail + current).properties(height=380), width="stretch")
    st.caption(
        "Each pixel is one possible pair of weights, coloured by its loss (bright = "
        "low). The red trail is the path gradient descent has taken so far. With a "
        "good learning rate it rolls steadily into the bright valley.",
    )

st.markdown("#### 📉 Loss over the training steps")
st.altair_chart(
    alt.Chart(path)
    .mark_line(color="#60a5fa", point=len(path) <= 60)
    .encode(
        x=alt.X("Step:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Loss:Q", scale=alt.Scale(type="log"), title="Loss (log scale)"),
        tooltip=["Step", alt.Tooltip("Loss:Q", format=".4f")],
    )
    .properties(height=220),
    width="stretch",
)
if len(path) > 3 and (path["Loss"].diff() > 1e-9).sum() > len(path) // 5:  # noqa: PLR2004
    st.warning(
        "💥 The loss keeps going **up** on some steps: the learning rate is so large "
        "that each step jumps over the valley to the other side. Try a smaller one.",
    )
elif step_no >= 100 and path["Loss"].iloc[0] - loss_now < 0.1 * path["Loss"].iloc[0]:  # noqa: PLR2004
    st.info(
        "🐢 After 100+ steps the loss has hardly moved: the learning rate is too "
        "small. Training would get there eventually, but it wastes a lot of time.",
    )

with st.expander("📚 Gradient descent in plain words"):
    st.markdown(
        """
- **Neuron:** multiply each input by a weight, add them up with a bias, and push the
  sum through the *sigmoid* to get a probability. That's all a single neuron does.
- **Loss:** a number that says how wrong the predictions are. Here: *cross-entropy*,
  which punishes confident wrong answers very hard.
- **Gradient:** for each weight, *if I increase this weight a little, how much does
  the loss change?* Together these numbers point uphill.
- **Step:** move every weight a little in the opposite direction: downhill.
  Repeat. One full-data step is like one *epoch* on this tiny dataset.
- **Learning rate:** the step length. Too small = slow crawl. Too large = you jump
  over the valley and bounce around (or fly off completely).
- A deep network is thousands of these neurons stacked in layers, and it is trained
  with exactly the same loop.
""",
    )

takeaway(
    "Training a neural network is just walking downhill on the loss surface, one "
    "gradient step at a time. The learning rate is the most important knob: too small "
    "and nothing happens, too large and the loss explodes instead of shrinking.",
)

# --- Play loop: one frame per rerun ---
if st.session_state.pc_playing:
    run_steps(steps_per_frame)
    time.sleep(0.15)
    st.rerun()
