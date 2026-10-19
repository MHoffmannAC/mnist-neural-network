import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier, export_text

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
    set_state,
    takeaway,
    term,
    toggle,
)

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Decision Tree NFL Playground")
apply_base_css("green")
st.markdown(
    """
<style>
    .rules-container {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 0.5rem;
        padding: 1.5rem;
        font-family: 'Fira Code', 'Courier New', monospace;
        font-size: 0.8rem;
        color: #10b981;
        max-height: 500px;
        overflow-y: auto;
        white-space: pre;
        line-height: 1.4;
    }
</style>
""",
    unsafe_allow_html=True,
)

FEATURES = ["Rush", "Rec"]
MAX_DEPTH = 15


def preset(depth):
    return {
        "dt_roles": OVERLAP_ROLES,
        "dt_depth": depth,
        "dt_mode": "Exact (Full Tree)",
        "dt_is_training": False,
        "dt_current_depth": 1,
    }


PRESETS = {
    "🪵 Stump (depth 1)": preset(1),
    "✅ Just right (depth 2)": preset(2),
    "🌲 Overgrown (depth 15)": preset(15),
}

# --- Initialization & Session State ---
for key, default in {
    "dt_roles": DEFAULT_ROLES,
    "dt_depth": 5,
    "dt_mode": "Exact (Full Tree)",
    "dt_is_training": False,
    "dt_current_depth": 1,
}.items():
    st.session_state.setdefault(key, default)

# --- Sidebar ---
with st.sidebar:
    st.title("🌳 Decision Tree Hyperparameters")
    advanced = advanced_mode()

    selected_roles = select_roles(key="dt_roles")
    test_size = test_size_control()

    st.markdown("---")
    st.subheader("2. Execution Mode")
    mode = st.radio(
        "Model Logic",
        ["Exact (Full Tree)", "Iterative (Growth)"],
        key="dt_mode",
        help="Exact shows the tree at its final depth. Iterative shows the tree growing level by level.",
    )

    st.markdown("---")
    st.subheader("3. Tree Tuning")
    max_depth_target = st.slider(
        "Max Depth",
        1,
        MAX_DEPTH,
        key="dt_depth",
        help="How many yes/no questions the tree may ask in a row. Deeper trees fit "
        "the training players better but can overfit. " + term("overfitting"),
    )

    criterion, min_samples_split, show_lines, step_delay = "gini", 2, True, 1.0
    if advanced:
        criterion = st.selectbox(
            "Split Criterion",
            ["gini", "entropy"],
            index=0,
            help="Gini measures impurity; Entropy measures information gain.",
        )
        min_samples_split = st.slider(
            "Min Samples to Split",
            2,
            20,
            2,
            help="A node with fewer training players than this is not split further. "
            "Larger values keep the tree simpler.",
        )
        show_lines = st.checkbox(
            "Show Decision Lines",
            value=True,
            help="Draw the lines where the tree makes its cuts.",
        )
        if mode == "Iterative (Growth)":
            step_delay = st.slider("Step Delay (seconds)", 0.1, 3.0, 1.0)

    st.markdown("---")

    if mode == "Iterative (Growth)":
        col1, col2 = st.columns(2)
        with col1:
            if st.session_state.dt_current_depth >= max_depth_target:
                btn_label = "✅ Finished"
                btn_disabled = True
            else:
                btn_label = "⏸ Pause" if st.session_state.dt_is_training else "🚀 Grow"
                btn_disabled = False
            st.button(
                btn_label,
                disabled=btn_disabled,
                on_click=toggle,
                args=("dt_is_training",),
            )
        with col2:
            st.button(
                "♻️ Reset",
                on_click=set_state,
                args=({"dt_is_training": False, "dt_current_depth": 1},),
            )
    else:
        st.info("Exact mode computes the tree for the full depth instantly.")

# --- Data Prep ---
st.title("🌳 Decision Tree NFL Playground")
page_intro(
    "A decision tree classifies players by asking a series of yes/no questions, such "
    "as *Rushing yards > 400?*. Each question splits the players into two groups, "
    "until every group is (almost) one role. We train it on "
    f"{1 - test_size:.0%} of the players and test it on the {test_size:.0%} it has "
    "never seen.",
    [
        "Click **🪵 Stump**: with only one question the tree can't tell four roles "
        "apart (*underfitting*).",
        "Click **✅ Just right**, then **🌲 Overgrown**: training accuracy climbs to "
        "100%, but what happens to the **test** accuracy?",
        "Look at the *Accuracy vs. depth* chart: where does the test curve peak?",
        "Switch to **Iterative (Growth)** to watch the tree add one level at a time.",
    ],
)
st.markdown("**Try this:**")
preset_buttons(PRESETS)

if len(selected_roles) < 2:
    st.warning(
        "Please select at least **two** roles in the sidebar to perform classification.",
    )
    st.stop()

df = generate_ml_data(selected_roles)
train, test, df = split_players(df, test_size)
X_train, y_train = train[FEATURES], train["True Role"]
X_test, y_test = test[FEATURES], test["True Role"]

# --- Decision Tree Logic ---
current_depth = (
    max_depth_target
    if mode == "Exact (Full Tree)"
    else min(st.session_state.dt_current_depth, max_depth_target)
)


def fit_tree(depth):
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=depth,
        min_samples_split=min_samples_split,
        random_state=42,
    ).fit(X_train, y_train)


model = fit_tree(current_depth)
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

# Train/test accuracy for every depth: the classic overfitting curve
depth_curve = pd.DataFrame(
    [
        {"Depth": d, "Split": split, "Accuracy": m.score(X, y)}
        for d in range(1, MAX_DEPTH + 1)
        for m in [fit_tree(d)]
        for split, X, y in (("Train", X_train, y_train), ("Test", X_test, y_test))
    ],
)


# --- Extracting Split Lines for Visualization ---
def get_split_lines(tree, node_id, x_min, x_max, y_min, y_max, lines):
    # If leaf node, stop
    if tree.feature[node_id] == -2:  # noqa: PLR2004
        return

    feature = tree.feature[node_id]
    threshold = tree.threshold[node_id]

    if feature == 0:  # Rushing Yards Split (Vertical Line)
        lines.append({"x1": threshold, "x2": threshold, "y1": y_min, "y2": y_max})
        get_split_lines(
            tree, tree.children_left[node_id], x_min, threshold, y_min, y_max, lines
        )
        get_split_lines(
            tree, tree.children_right[node_id], threshold, x_max, y_min, y_max, lines
        )
    else:  # Receiving Yards Split (Horizontal Line)
        lines.append({"x1": x_min, "x2": x_max, "y1": threshold, "y2": threshold})
        get_split_lines(
            tree, tree.children_left[node_id], x_min, x_max, y_min, threshold, lines
        )
        get_split_lines(
            tree, tree.children_right[node_id], x_min, x_max, threshold, y_max, lines
        )


# --- Status ---
if mode == "Iterative (Growth)":
    if st.session_state.dt_current_depth >= max_depth_target:
        status_text = "✅ Depth Reached"
    elif st.session_state.dt_is_training:
        status_text = "🟢 Growing..."
    else:
        status_text = "🟡 Idle"
    st.markdown(
        f"**Current Depth:** `{current_depth} / {max_depth_target}` | Status: {status_text}",
    )
else:
    st.markdown(f"**Status:** ✅ Full Tree Computed (Depth: {max_depth_target})")

# --- Boundary Boundaries ---
x_max_val = df["Rush"].max() + 150
y_max_val = df["Rec"].max() + 150

split_lines = []
get_split_lines(model.tree_, 0, 0, x_max_val, 0, y_max_val, split_lines)
lines_df = pd.DataFrame(split_lines)

# --- Decision Boundary Background Calculation ---
h = 20
xx, yy = np.meshgrid(np.arange(0, x_max_val, h), np.arange(0, y_max_val, h))
grid_df = pd.DataFrame({"Rush": xx.ravel(), "Rec": yy.ravel()})
grid_df["Predicted_Role"] = model.predict(grid_df[FEATURES])
grid_df["Rush2"] = grid_df["Rush"] + h
grid_df["Rec2"] = grid_df["Rec"] + h

# --- Main Columns ---
score_cards(train_acc, test_acc)
col_viz, col_rules = st.columns([2, 1])

with col_viz:
    m1, m2 = st.columns(2)
    with m1:
        metric_card("Total Nodes", f"{model.tree_.node_count}")
    with m2:
        metric_card("Total Cuts", f"{len(lines_df)}")
    st.markdown("<br>", unsafe_allow_html=True)

    color_scale = role_scale(selected_roles)
    background = (
        alt.Chart(grid_df)
        .mark_rect(opacity=0.3)
        .encode(
            x=alt.X(
                "Rush:Q",
                title="Rushing Yards",
                scale=alt.Scale(domain=[0, x_max_val]),
            ),
            x2="Rush2:Q",
            y=alt.Y(
                "Rec:Q",
                title="Receiving Yards",
                scale=alt.Scale(domain=[0, y_max_val]),
            ),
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

    layers = [background]
    if show_lines and not lines_df.empty:
        layers.append(
            alt.Chart(lines_df)
            .mark_rule(color="white", strokeWidth=2, opacity=0.6)
            .encode(x="x1:Q", x2="x2:Q", y="y1:Q", y2="y2:Q"),
        )
    layers.append(points)

    st.altair_chart(
        alt.layer(*layers).properties(width="container", height=500).interactive(),
        width="stretch",
    )
    st.caption(
        "Circles: training players (the tree learns from them). Diamonds with a white "
        "outline: test players (only used to check the tree).",
    )

with col_rules:
    st.subheader("📜 Current Decision Rules")
    st.write("This is the 'if-then' logic learned from the training players:")
    raw_rules = export_text(model, feature_names=["Rushing Yards", "Receiving Yards"])
    formatted_rules = raw_rules.replace("class: ", "Predict: ")
    st.markdown(
        f"""<div class="rules-container">{formatted_rules}</div>""",
        unsafe_allow_html=True,
    )
    st.info(
        """White lines show exactly where the model divides the space.
        Each line is constrained by the lines that came before it.""",
    )

# --- Accuracy vs. depth ---
st.subheader("📈 Accuracy vs. depth")
shown = (
    depth_curve
    if mode == "Exact (Full Tree)"
    else depth_curve[depth_curve["Depth"] <= current_depth]
)
curve = (
    alt.Chart(shown)
    .mark_line(point=True)
    .encode(
        x=alt.X("Depth:O", axis=alt.Axis(labelAngle=0), title="Max Depth"),
        y=alt.Y("Accuracy:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Split:N",
            scale=alt.Scale(domain=["Train", "Test"], range=["#34d399", "#f472b6"]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=["Depth", "Split", alt.Tooltip("Accuracy:Q", format=".1%")],
    )
)
marker = (
    alt.Chart(pd.DataFrame({"Depth": [current_depth]}))
    .mark_rule(color="#f8fafc", strokeDash=[4, 4])
    .encode(x="Depth:O")
)
st.altair_chart((curve + marker).properties(height=260), width="stretch")
best_depth = int(
    depth_curve[depth_curve["Split"] == "Test"]
    .sort_values("Accuracy")
    .iloc[-1]["Depth"],
)
st.caption(
    "Green: accuracy on the training players. Pink: accuracy on the test players. "
    "Deeper trees keep improving on the training players, but after a point they only "
    f"memorise noise and the test accuracy stops improving or drops. Here the best "
    f"test accuracy is reached at depth **{best_depth}** (dashed line: your tree).",
)

st.subheader("🔎 Where does the tree go wrong?")
classification_report_section(y_test, model.predict(X_test))

# --- Explanation Section ---
st.markdown("---")
col_exp1, col_exp2 = st.columns(2)

with col_exp1:
    st.subheader("What are axis-aligned splits?")
    st.write("""
    Decision Trees only make one decision at a time based on a single variable.
    This creates the "nested boxes" structure you see.

    - **Vertical Lines**: Splitting based on Rushing Yards.
    - **Horizontal Lines**: Splitting based on Receiving Yards.
    """)

with col_exp2:
    st.subheader("Recursive Partitioning")
    st.write("""
    In **Iterative Mode**, you are watching the tree grow.
    Notice how early lines cross the whole map, while deeper lines are "boxed in" by
    previous decisions. This is the core of how decision trees build complex boundaries
    out of simple rules.
    """)

takeaway(
    "Never judge a model on the data it was trained on. A deep enough tree can carve "
    "out a box for every single training player and reach 100% training accuracy; "
    "only the test players reveal whether it learned the roles or just memorised.",
)

# --- Training / Growth Loop ---
if mode == "Iterative (Growth)" and st.session_state.dt_is_training:
    if st.session_state.dt_current_depth < max_depth_target:
        time.sleep(step_delay)
        st.session_state.dt_current_depth += 1
        st.rerun()
    else:
        st.session_state.dt_is_training = False
        st.rerun()
