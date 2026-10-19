import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from pages.utils.ml import (
    DEFAULT_ROLES,
    OVERLAP_ROLES,
    classification_report_section,
    generate_ml_data,
    role_scale,
    score_cards,
    select_roles,
    split_players,
    test_size_control,
)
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

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Logistic Regression NFL Playground")
apply_base_css("amber")
st.markdown(
    """
<style>
    .coef-container {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 0.5rem;
        padding: 1.5rem;
        font-family: 'Fira Code', monospace;
        font-size: 0.75rem;
        color: #fbbf24;
        max-height: 600px;
        overflow-y: auto;
        white-space: pre;
        line-height: 1.6;
    }
</style>
""",
    unsafe_allow_html=True,
)

FEATURES = ["Rush", "Rec"]
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
DEGREES = [1, 2, 3, 6]


def preset(c, degree):
    return {
        "lr_roles": OVERLAP_ROLES,
        "lr_c": c,
        "lr_degree": degree,
        "lr_mode": "Exact (Solver)",
    }


PRESETS = {
    "🔒 Too strict (C = 0.01)": preset(0.01, 1),
    "✅ Balanced (C = 1)": preset(1.0, 1),
    "🌀 Curvy (degree 6, C = 100)": preset(100.0, 6),
}

# --- Initialization & Session State ---
for key, default in {
    "lr_roles": DEFAULT_ROLES,
    "lr_c": 1.0,
    "lr_degree": 1,
    "lr_mode": "Exact (Solver)",
    "lr_is_training": False,
    "lr_current_iteration": 0,
    "lr_history": [],
}.items():
    st.session_state.setdefault(key, default)


def reset_iterative():
    st.session_state.lr_is_training = False
    st.session_state.lr_current_iteration = 0
    st.session_state.lr_history = []
    st.session_state.pop("lr_model", None)


# --- Sidebar ---
with st.sidebar:
    st.title("📈 Logistic Regression")
    advanced = advanced_mode()

    selected_roles = select_roles(key="lr_roles")
    test_size = test_size_control()

    st.markdown("---")
    st.subheader("2. Execution Mode")
    mode = st.radio(
        "Model Logic",
        ["Exact (Solver)", "Iterative (Gradient Descent)"],
        key="lr_mode",
        help="Exact finds the best lines instantly. Iterative shows the model learning step-by-step.",
    )

    st.markdown("---")
    st.subheader("3. Model Tuning")
    c_param = st.select_slider(
        "Inverse Regularization (C)",
        C_VALUES,
        key="lr_c",
        help="Low C = strong regularisation: small weights and smooth, cautious "
        "boundaries (can underfit). High C = the model may use large weights to fit "
        "every training player.",
    )
    degree = st.select_slider(
        "Polynomial degree",
        DEGREES,
        key="lr_degree",
        help="1 = straight boundaries. Higher degrees add squared, cubed, ... "
        "features (Rush², Rush·Rec, ...) so the boundaries can curve.",
    )

    use_balanced, seed_val = True, 42
    learning_rate, max_iter, step_delay = 0.01, 100, 0.1
    if advanced:
        use_balanced = st.checkbox(
            "Balanced Class Weights",
            value=True,
            help="Give every role the same total weight: mistakes on roles with fewer "
            "players (e.g. 25 Pocket QBs vs. 40 Outside WRs) count more, so the model "
            "doesn't simply favour the biggest group.",
        )
        seed_val = st.slider("Random Seed (iterative start)", 0, 100, 42)
    if mode == "Iterative (Gradient Descent)":
        st.markdown("---")
        st.subheader("4. Iteration Settings")
        max_iter = st.number_input("Max Iterations", 10, 500, 100)
        if advanced:
            learning_rate = st.selectbox(
                "Learning Speed",
                [0.001, 0.01, 0.1, 0.5],
                index=1,
                help=term("learning_rate"),
            )
            step_delay = st.slider("Step Delay (seconds)", 0.05, 1.0, 0.1)

    st.markdown("---")

    # Reset the iterative model whenever the setup changes
    current_config = {
        "roles": sorted(selected_roles),
        "test_size": test_size,
        "degree": degree,
        "C": c_param,
        "seed": seed_val,
        "balanced": use_balanced,
        "lr": learning_rate,
    }
    if st.session_state.get("lr_config") != current_config:
        st.session_state.lr_config = current_config
        reset_iterative()

    if mode == "Iterative (Gradient Descent)":
        col1, col2 = st.columns(2)
        with col1:
            if st.session_state.lr_current_iteration >= max_iter:
                btn_label = "✅ Finished"
                btn_disabled = True
            else:
                btn_label = "⏸ Pause" if st.session_state.lr_is_training else "🚀 Train"
                btn_disabled = False
            st.button(
                btn_label,
                disabled=btn_disabled,
                on_click=toggle,
                args=("lr_is_training",),
            )
        with col2:
            st.button("♻️ Reset", on_click=reset_iterative)

# --- Intro ---
st.title("📈 Logistic Regression NFL Playground")
page_intro(
    "Logistic regression gives every role a score: a weighted sum of the player's "
    "stats. The role with the highest score wins, and the scores are turned into "
    "probabilities. Because the scores are straight-line formulas, the boundaries "
    "between roles are straight lines, unless we add polynomial features.",
    [
        "Click **🔒 Too strict**: strong regularisation keeps the weights so small "
        "that the model can't separate the roles (*underfitting*).",
        "Click **✅ Balanced** and look at the white boundary lines.",
        "Click **🌀 Curvy**: degree-6 features bend the boundaries around the "
        "training players. Does the **test** accuracy improve?",
    ],
)
st.markdown("**Try this:**")
preset_buttons(PRESETS)

# --- Data Prep ---
if len(selected_roles) < 2:
    st.warning("Please select at least **two** roles to begin.")
    st.stop()

df = generate_ml_data(selected_roles)
train, test, df = split_players(df, test_size)

le = LabelEncoder().fit(df["True Role"])
y_train = le.transform(train["True Role"])
y_test = le.transform(test["True Role"])
classes = np.arange(len(le.classes_))

# Scaling and polynomial features are fitted on the training players only
scaler = StandardScaler().fit(train[FEATURES])
poly = PolynomialFeatures(degree=degree, include_bias=False).fit(
    scaler.transform(train[FEATURES]),
)
# High powers get huge; re-standardise them so gradient descent stays stable
poly_scaler = StandardScaler().fit(poly.transform(scaler.transform(train[FEATURES])))
feature_names = poly.get_feature_names_out(FEATURES)


def to_input(frame):
    """Raw yards -> model input (scaled, plus polynomial features if degree > 1)."""
    x = scaler.transform(pd.DataFrame(frame, columns=FEATURES))
    if degree == 1:
        return x
    return poly_scaler.transform(poly.transform(x))


X_train = to_input(train[FEATURES])
X_test = to_input(test[FEATURES])

# --- Model Logic ---
class_weight = "balanced" if use_balanced else None

if mode == "Exact (Solver)":
    model = LogisticRegression(
        C=c_param,
        solver="lbfgs",
        max_iter=10000,
        class_weight=class_weight,
    )
    model.fit(X_train, y_train)
else:
    if "lr_model" not in st.session_state:
        model = SGDClassifier(
            loss="log_loss",
            alpha=1 / (c_param * len(train)),
            learning_rate="constant",
            eta0=learning_rate,
            random_state=seed_val,
        )
        # Start from random weights so the boundaries visibly move into place
        rng = np.random.default_rng(seed_val)
        n_out = len(classes) if len(classes) > 2 else 1  # noqa: PLR2004
        model.coef_ = rng.normal(size=(n_out, X_train.shape[1])) * 2.0
        model.intercept_ = rng.normal(size=n_out) * 2.0
        model.classes_ = classes
        st.session_state.lr_model = model
    model = st.session_state.lr_model

train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

# --- Status ---
if mode == "Iterative (Gradient Descent)":
    if st.session_state.lr_current_iteration >= max_iter:
        status_text = "✅ Training Complete"
    elif st.session_state.lr_is_training:
        status_text = "🟢 Training..."
    else:
        status_text = "🟡 Idle"
    st.markdown(
        f"**Iteration:** `{st.session_state.lr_current_iteration} / {max_iter}` | Status: {status_text}",
    )
else:
    st.markdown("**Status:** ✅ Optimal Boundary Found (Exact Mode)")

# --- Calculations & Visualization ---
x_max, y_max = df["Rush"].max() + 150, df["Rec"].max() + 150
h = 15
xx, yy = np.meshgrid(np.arange(0, x_max, h), np.arange(0, y_max, h))
grid_raw = np.c_[xx.ravel(), yy.ravel()]
grid_df = pd.DataFrame(
    {
        "Rush": xx.ravel(),
        "Rec": yy.ravel(),
        "Rush2": xx.ravel() + h,
        "Rec2": yy.ravel() + h,
        "Predicted_Role": le.inverse_transform(model.predict(to_input(grid_raw))),
    },
)

# --- Calculating Decision Lines (Only for Linear Case) ---
lines_data = []
if degree == 1:
    # Normalize coefs/intercepts for binary case
    if len(classes) == 2:  # noqa: PLR2004
        W = np.vstack([-model.coef_, model.coef_])
        B = np.array([-model.intercept_[0], model.intercept_[0]])
    else:
        W = model.coef_
        B = model.intercept_

    # Pairwise boundaries
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            dw = W[i] - W[j]
            db = B[i] - B[j]

            if abs(dw[1]) > 1e-5:  # noqa: PLR2004
                # We sample the line across the visible domain
                x_ends = np.array([0, x_max])
                x_ends_scaled = (x_ends - scaler.mean_[0]) / scaler.scale_[0]
                y_ends_scaled = -(dw[0] * x_ends_scaled + db) / dw[1]
                y_ends = y_ends_scaled * scaler.scale_[1] + scaler.mean_[1]

                samples = 100
                sample_xs = np.linspace(x_ends[0], x_ends[1], samples)
                sample_ys = np.linspace(y_ends[0], y_ends[1], samples)
                # A segment is "active" if one of its two roles wins at its midpoint
                mids = np.c_[
                    (sample_xs[:-1] + sample_xs[1:]) / 2,
                    (sample_ys[:-1] + sample_ys[1:]) / 2,
                ]
                mid_winners = model.predict(to_input(mids))

                for s in range(samples - 1):
                    x1, x2 = sample_xs[s], sample_xs[s + 1]
                    y1, y2 = sample_ys[s], sample_ys[s + 1]

                    # Only plot segments that fall within the y-bounds of the chart
                    if (y1 < 0 and y2 < 0) or (y1 > y_max and y2 > y_max):
                        continue

                    is_active = mid_winners[s] in (classes[i], classes[j])
                    lines_data.append(
                        {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "Pair": f"{le.classes_[i]} vs {le.classes_[j]}",
                            "Active": "Solid" if is_active else "Dotted",
                        },
                    )

lines_df = pd.DataFrame(lines_data)

# --- Layout ---
score_cards(train_acc, test_acc)
col_viz, col_rules = st.columns([2, 1])

with col_viz:
    m1, m2 = st.columns(2)
    with m1:
        metric_card("Weights", f"{model.coef_.size + model.intercept_.size}")
    with m2:
        metric_card("Players (train / test)", f"{len(train)} / {len(test)}")
    st.markdown("<br>", unsafe_allow_html=True)

    color_scale = role_scale(selected_roles)
    background = (
        alt.Chart(grid_df)
        .mark_rect(opacity=0.3)
        .encode(
            x=alt.X(
                "Rush:Q",
                title="Rushing Yards",
                scale=alt.Scale(domain=[0, x_max]),
            ),
            x2="Rush2:Q",
            y=alt.Y(
                "Rec:Q",
                title="Receiving Yards",
                scale=alt.Scale(domain=[0, y_max]),
            ),
            y2="Rec2:Q",
            color=alt.Color("Predicted_Role:N", scale=color_scale, legend=None),
        )
    )
    points = (
        alt.Chart(df)
        .mark_point(size=80, filled=True, opacity=0.95)
        .encode(
            x="Rush:Q",
            y="Rec:Q",
            color=alt.Color("True Role:N", scale=color_scale, title="Real Role"),
            shape=alt.Shape(
                "Split:N",
                scale=alt.Scale(domain=["Train", "Test"], range=["circle", "diamond"]),
                title="Split",
            ),
            stroke=alt.condition(
                alt.datum.Split == "Test", alt.value("white"), alt.value("black")
            ),
            strokeWidth=alt.condition(
                alt.datum.Split == "Test", alt.value(1.5), alt.value(0.5)
            ),
            tooltip=["True Role", "Split", "Rush", "Rec"],
        )
    )

    layers = [background, points]
    if not lines_df.empty:
        # Active lines (solid, thick)
        layers.append(
            alt.Chart(lines_df[lines_df["Active"] == "Solid"])
            .mark_rule(color="white", opacity=0.8, strokeWidth=2)
            .encode(x="x1:Q", y="y1:Q", x2="x2:Q", y2="y2:Q"),
        )
        # Inactive lines (dotted, thin)
        layers.append(
            alt.Chart(lines_df[lines_df["Active"] == "Dotted"])
            .mark_rule(color="white", opacity=0.3, strokeWidth=1, strokeDash=[4, 4])
            .encode(x="x1:Q", y="y1:Q", x2="x2:Q", y2="y2:Q"),
        )

    st.altair_chart(
        alt.layer(*layers).properties(width="container", height=500).interactive(),
        width="stretch",
    )
    st.caption(
        "Circles: training players. Diamonds with a white outline: test players."
        + (
            " White lines: the boundaries between pairs of roles."
            if degree == 1
            else ""
        ),
    )

with col_rules:
    st.subheader("⚖️ Model Coefficients")
    st.write(
        "Weights for each role's score (on standardised features"
        + (", so the numbers can be compared" if degree == 1 else "")
        + ").",
    )

    # Extract coefficients correctly for binary vs multinomial
    if len(classes) == 2:  # noqa: PLR2004
        display_W = np.vstack([-model.coef_, model.coef_])
        display_B = np.array([-model.intercept_[0], model.intercept_[0]])
    else:
        display_W = model.coef_
        display_B = model.intercept_

    separator = "----------------\n"
    coef_text = separator
    for i, role in enumerate(le.classes_):
        coef_text += f"[{role}]\n"
        coef_text += f"Intercept: {display_B[i]:.3f}\n"
        for fname, weight in zip(feature_names, display_W[i], strict=True):
            coef_text += f" {fname}: {weight:+.3f}\n"
        coef_text += separator

    st.markdown(
        f'<div class="coef-container">{coef_text}</div>',
        unsafe_allow_html=True,
    )

# --- History Plot ---
if mode == "Iterative (Gradient Descent)" and st.session_state.lr_history:
    st.markdown("---")
    st.subheader("📈 Accuracy Over Time")
    hist_df = pd.DataFrame(
        st.session_state.lr_history, columns=["Iteration", "Train", "Test"]
    ).melt("Iteration", var_name="Split", value_name="Accuracy")
    st.altair_chart(
        alt.Chart(hist_df)
        .mark_line()
        .encode(
            x="Iteration:Q",
            y=alt.Y("Accuracy:Q", axis=alt.Axis(format=".0%")),
            color=alt.Color(
                "Split:N",
                scale=alt.Scale(domain=["Train", "Test"], range=["#fbbf24", "#f472b6"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Iteration", "Split", alt.Tooltip("Accuracy:Q", format=".1%")],
        )
        .properties(width="container", height=200),
        width="stretch",
    )

st.subheader("🔎 Where does the model go wrong?")
classification_report_section(
    test["True Role"],
    le.inverse_transform(model.predict(X_test)),
)

takeaway(
    "Regularisation (C) is the dial between underfitting and overfitting. Logistic "
    "regression is a simple model, so it rarely overfits badly. In the *Curvy* preset "
    "the degree-6 features fit the training players better, but the test accuracy "
    "stays at the straight-line model's level: extra flexibility only helps if the "
    "data really needs it.",
)

# --- Training Loop ---
# At the end so all UI elements (including the history plot) render before st.rerun()
if mode == "Iterative (Gradient Descent)" and st.session_state.lr_is_training:
    if st.session_state.lr_current_iteration < max_iter:
        time.sleep(step_delay)
        sample_weights = (
            compute_sample_weight("balanced", y_train) if use_balanced else None
        )
        model.partial_fit(
            X_train,
            y_train,
            classes=classes,
            sample_weight=sample_weights,
        )
        st.session_state.lr_current_iteration += 1
        st.session_state.lr_history.append(
            (
                st.session_state.lr_current_iteration,
                model.score(X_train, y_train),
                model.score(X_test, y_test),
            ),
        )
        st.rerun()
    else:
        st.session_state.lr_is_training = False
        st.rerun()
