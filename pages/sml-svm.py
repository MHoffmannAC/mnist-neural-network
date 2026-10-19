import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
st.set_page_config(layout="wide", page_title="SVM NFL Playground")
apply_base_css("blue")

FEATURES = ["Rush", "Rec"]
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
GAMMA_VALUES = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
MAX_ITERATIONS = 300  # SGD with a constant step may never meet the tolerance


def preset(c, gamma):
    return {
        "svm_roles": OVERLAP_ROLES,
        "svm_c": c,
        "svm_gamma": gamma,
        "svm_mode": "Exact (SVC)",
    }


PRESETS = {
    "🧈 Too soft (C = 0.01)": preset(0.01, 0.5),
    "✅ Balanced (C = 1, γ = 0.5)": preset(1.0, 0.5),
    "🪡 Too wiggly (C = 100, γ = 50)": preset(100.0, 50.0),
}

# --- Initialization & Session State ---
for key, default in {
    "svm_roles": DEFAULT_ROLES,
    "svm_c": 1.0,
    "svm_gamma": 0.5,
    "svm_mode": "Exact (SVC)",
    "svm_is_training": False,
    "svm_iteration": 0,
    "svm_history": [],
    "svm_converged": False,
}.items():
    st.session_state.setdefault(key, default)


def reset_iterative():
    st.session_state.svm_is_training = False
    st.session_state.svm_iteration = 0
    st.session_state.svm_history = []
    st.session_state.svm_converged = False
    st.session_state.pop("svm_iter_model", None)
    st.session_state.pop("svm_rbf", None)


# --- Sidebar ---
with st.sidebar:
    st.title("🛡️ SVM Hyperparameters")
    advanced = advanced_mode()

    selected_roles = select_roles(key="svm_roles")
    test_size = test_size_control()

    st.markdown("---")
    st.subheader("2. Execution Mode")
    mode = st.radio(
        "Model Type",
        ["Exact (SVC)", "Iterative (SGD)"],
        key="svm_mode",
        help="Exact solves for the widest-margin boundary (for the chosen C and kernel) "
        "instantly. Iterative shows the learning process.",
    )

    st.markdown("---")
    st.subheader("3. Model Tuning")
    c_param = st.select_slider(
        "C (Regularization)",
        C_VALUES,
        key="svm_c",
        help="Low C: a soft, wide margin that tolerates mistakes (can underfit). "
        "High C: punish every training mistake (can overfit).",
    )
    gamma = st.select_slider(
        "Gamma (Complexity)",
        GAMMA_VALUES,
        key="svm_gamma",
        help="How far one player's influence reaches. Low gamma: smooth, broad "
        "boundaries. High gamma: tiny islands around single players (overfitting).",
    )

    learning_rate, tol = 0.01, 0.001
    if advanced and mode == "Iterative (SGD)":
        learning_rate = st.selectbox("Learning Speed", [0.001, 0.01, 0.1, 0.5], index=1)
        tol = st.slider("Convergence Tolerance", 0.0001, 0.01, 0.001, format="%.4f")

    config = {
        "roles": sorted(selected_roles),
        "test_size": test_size,
        "C": c_param,
        "gamma": gamma,
        "lr": learning_rate,
    }
    if st.session_state.get("svm_config") != config:
        st.session_state.svm_config = config
        reset_iterative()

    st.markdown("---")

    if mode == "Iterative (SGD)":
        col1, col2 = st.columns(2)
        with col1:
            if st.session_state.svm_converged:
                btn_label = "✅ Done"
                btn_disabled = True
            else:
                btn_label = (
                    "⏸ Pause" if st.session_state.svm_is_training else "🚀 Train"
                )
                btn_disabled = False
            st.button(
                btn_label,
                disabled=btn_disabled,
                on_click=toggle,
                args=("svm_is_training",),
            )
        with col2:
            st.button("♻️ Reset", on_click=reset_iterative)
    else:
        st.info("Exact mode computes the optimal boundary instantly.")

# --- Intro ---
st.title("🛡️ SVM NFL Playground")
page_intro(
    "A Support Vector Machine draws the boundary between roles with the **widest "
    "possible margin**: as far as possible from the closest players of each role. "
    "Only these closest players, the *support vectors*, decide where the boundary "
    "goes. With the RBF kernel the boundary can curve.",
    [
        "Click **🧈 Too soft**: with a tiny C the SVM barely cares about mistakes and "
        "underfits.",
        "Click **🪡 Too wiggly**: islands form around single players. Training "
        "accuracy hits 100%, but check the **test** accuracy.",
        "Click **✅ Balanced** and compare the confusion matrix: which roles are "
        "still confused?",
    ],
)
st.markdown("**Try this:**")
preset_buttons(PRESETS)

# --- Data Prep ---
if len(selected_roles) < 2:
    st.warning(
        "Please select at least **two** roles in the sidebar to perform classification.",
    )
    st.stop()

df = generate_ml_data(selected_roles)
train, test, df = split_players(df, test_size)
y_train, y_test = train["True Role"].to_numpy(), test["True Role"].to_numpy()
classes = np.unique(y_train)

# Scale with statistics from the training players only
scaler = StandardScaler().fit(train[FEATURES])
X_train = scaler.transform(train[FEATURES])
X_test = scaler.transform(test[FEATURES])

# --- Model Logic ---
support_vectors = None

if mode == "Exact (SVC)":
    model = SVC(kernel="rbf", C=c_param, gamma=gamma)
    model.fit(X_train, y_train)
    support_vectors = train.iloc[model.support_]

    def predict(x):
        return model.predict(x)

    fitted = True
else:
    # The "Iterative" approximation: random RBF features + a linear SVM trained by SGD
    if "svm_iter_model" not in st.session_state:
        st.session_state.svm_rbf = RBFSampler(
            gamma=gamma, n_components=100, random_state=42
        ).fit(X_train)
        st.session_state.svm_iter_model = SGDClassifier(
            loss="hinge",
            alpha=1 / (c_param * len(train)),
            learning_rate="constant",
            eta0=learning_rate,
            random_state=42,
        )
    model = st.session_state.svm_iter_model
    rbf_feature = st.session_state.svm_rbf
    fitted = hasattr(model, "coef_")

    def predict(x):
        if not fitted:
            return np.full(len(x), classes[0])
        return model.predict(rbf_feature.transform(x))


train_acc = float(np.mean(predict(X_train) == y_train)) if fitted else 0.0
test_acc = float(np.mean(predict(X_test) == y_test)) if fitted else 0.0

# --- Status ---
if mode == "Iterative (SGD)":
    status_text = (
        "🟢 Training..."
        if st.session_state.svm_is_training
        else ("✅ Done" if st.session_state.svm_converged else "🟡 Idle")
    )
    st.markdown(
        f"**Iteration:** `{st.session_state.svm_iteration}` | Status: {status_text}",
    )
else:
    st.markdown("**Status:** ✅ Optimal Boundary Found (Exact Solver)")

# --- Decision Boundary Calculation ---
x_max = df["Rush"].max() + 150
y_max = df["Rec"].max() + 150
h = 25
xx, yy = np.meshgrid(np.arange(0, x_max, h), np.arange(0, y_max, h))
grid_df = pd.DataFrame({"Rush": xx.ravel(), "Rec": yy.ravel()})
grid_df["Predicted_Role"] = predict(scaler.transform(grid_df[FEATURES]))
grid_df["Rush2"] = grid_df["Rush"] + h
grid_df["Rec2"] = grid_df["Rec"] + h

# --- Metrics ---
score_cards(train_acc, test_acc)
m1, m2 = st.columns(2)
with m1:
    if mode == "Exact (SVC)":
        metric_card("Support Vectors", f"{len(model.support_)} of {len(train)}")
    else:
        metric_card("Iterations", f"{st.session_state.svm_iteration}")
with m2:
    metric_card("Players (train / test)", f"{len(train)} / {len(test)}")
st.markdown("<br>", unsafe_allow_html=True)

# --- Plotting ---
color_scale = role_scale(selected_roles)
background = (
    alt.Chart(grid_df)
    .mark_rect(opacity=0.3)
    .encode(
        x=alt.X("Rush:Q", title="Rushing Yards", scale=alt.Scale(domain=[0, x_max])),
        x2="Rush2:Q",
        y=alt.Y("Rec:Q", title="Receiving Yards", scale=alt.Scale(domain=[0, y_max])),
        y2="Rec2:Q",
        color=alt.Color("Predicted_Role:N", scale=color_scale, legend=None),
        tooltip=alt.value(None),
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

# Halos for the support vectors (exact mode only)
if support_vectors is not None:
    layers.insert(
        1,
        alt.Chart(support_vectors)
        .mark_point(size=180, shape="circle", stroke="white", strokeWidth=2)
        .encode(x="Rush:Q", y="Rec:Q"),
    )

st.altair_chart(
    alt.layer(*layers).properties(width="container", height=600).interactive(),
    width="stretch",
)
st.caption(
    "Circles: training players. Diamonds with a white outline: test players. "
    + (
        "White rings: support vectors, the only players that define the boundary."
        if support_vectors is not None
        else ""
    ),
)

# --- Accuracy over iterations ---
if mode == "Iterative (SGD)" and st.session_state.svm_history:
    st.subheader("📈 Accuracy over iterations")
    hist_df = pd.DataFrame(
        st.session_state.svm_history, columns=["Iteration", "Train", "Test"]
    ).melt("Iteration", var_name="Split", value_name="Accuracy")
    st.altair_chart(
        alt.Chart(hist_df)
        .mark_line()
        .encode(
            x="Iteration:Q",
            y=alt.Y("Accuracy:Q", axis=alt.Axis(format=".0%")),
            color=alt.Color(
                "Split:N",
                scale=alt.Scale(domain=["Train", "Test"], range=["#60a5fa", "#f472b6"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Iteration", "Split", alt.Tooltip("Accuracy:Q", format=".1%")],
        )
        .properties(height=220),
        width="stretch",
    )

if fitted:
    st.subheader("🔎 Where does the SVM go wrong?")
    classification_report_section(y_test, predict(X_test))

# --- Explanation Section ---
st.markdown("---")
col_exp1, col_exp2 = st.columns(2)
with col_exp1:
    st.subheader("Exact vs. Iterative")
    st.write("""
    - **Exact (SVC)**: Uses a quadratic programming solver. It finds the exact optimum of the SVM objective: the widest
    margin for the chosen C and kernel. That is the best *training* objective, not a guarantee of the best test accuracy.
    - **Iterative (SGD)**: Approximates the SVM using gradient descent. It's useful for huge datasets where the exact solver is too slow,
    but for this size, it is less precise and doesn't explicitly identify support vectors.
    """)
with col_exp2:
    st.subheader("Why scale the features?")
    st.write(
        "The SVM measures distances between players. The features are standardised "
        "(mean 0, spread 1, computed on the training players only) so that rushing "
        "and receiving yards count equally. " + term("scaling"),
    )

takeaway(
    "C and gamma control how hard the SVM tries to fit the training players. Too "
    "little and it underfits; too much and it wraps tiny islands around single "
    "players, which look perfect on the training data and fail on new players.",
)

# --- Training Loop Logic ---
if (
    mode == "Iterative (SGD)"
    and st.session_state.svm_is_training
    and not st.session_state.svm_converged
):
    train_features = rbf_feature.transform(X_train)
    prev_coef = model.coef_.copy() if fitted else None

    model.partial_fit(train_features, y_train, classes=classes)
    st.session_state.svm_iteration += 1
    st.session_state.svm_history.append(
        (
            st.session_state.svm_iteration,
            model.score(train_features, y_train),
            model.score(rbf_feature.transform(X_test), y_test),
        ),
    )

    if (
        prev_coef is not None and np.linalg.norm(model.coef_ - prev_coef) < tol
    ) or st.session_state.svm_iteration >= MAX_ITERATIONS:
        st.session_state.svm_converged = True
        st.session_state.svm_is_training = False

    time.sleep(0.01)
    st.rerun()
