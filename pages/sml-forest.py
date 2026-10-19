import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from pages.utils.ml import (
    EXTRA_FEATURES,
    FEATURES,
    ROLES,
    classification_report_section,
    generate_ml_data,
    role_scale,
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
)

st.set_page_config(layout="wide", page_title="Random Forest NFL Playground")
apply_base_css("green")

ALL_FEATURES = FEATURES + EXTRA_FEATURES
TREE_COUNTS = [1, 2, 5, 10, 20, 50, 100, 200]
RF_SEEDS = 5  # the forest curve is averaged over a few random seeds (smoother)
GRID = 50


def get_data(roles, test_size):
    df = generate_ml_data(tuple(roles), extra_features=True)
    return split_players(df, test_size)


def make_models(n_trees, max_depth, learning_rate, max_features, seed=0):
    return {
        "Single tree": DecisionTreeClassifier(max_depth=max_depth, random_state=seed),
        "Random forest": RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=max_depth,
            max_features=max_features,
            random_state=seed,
        ),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=n_trees,
            learning_rate=learning_rate,
            max_depth=3,
            random_state=seed,
        ),
    }


@st.cache_data(max_entries=16, show_spinner="Growing trees...")
def fit_all(roles, test_size, n_trees, max_depth, learning_rate, max_features):  # noqa: PLR0913
    """Scores, importances, test predictions and 2D decision grids (small arrays only)."""
    train, test, _ = get_data(roles, test_size)
    results = {}
    for name, model in make_models(
        n_trees, max_depth, learning_rate, max_features
    ).items():
        model.fit(train[ALL_FEATURES], train["True Role"])
        results[name] = {
            "train": model.score(train[ALL_FEATURES], train["True Role"]),
            "test": model.score(test[ALL_FEATURES], test["True Role"]),
            "importance": model.feature_importances_,
            "test_pred": model.predict(test[ALL_FEATURES]),
        }

    # Decision boundaries on Rush/Rec only, so they can be drawn in 2D
    df = pd.concat([train, test])
    gx = np.linspace(0, df["Rush"].max() * 1.1, GRID + 1)
    gy = np.linspace(0, df["Rec"].max() * 1.1, GRID + 1)
    cx, cy = np.meshgrid((gx[:-1] + gx[1:]) / 2, (gy[:-1] + gy[1:]) / 2)
    grid_x = pd.DataFrame({"Rush": cx.ravel(), "Rec": cy.ravel()})
    grids = {}
    models_2d = make_models(n_trees, max_depth, learning_rate, max_features)
    for name in ("Single tree", "Random forest"):
        model = models_2d[name].fit(train[FEATURES], train["True Role"])
        grids[name] = model.predict(grid_x)
    return results, (gx, gy, grids)


@st.cache_data(max_entries=16, show_spinner="Comparing forest sizes...")
def accuracy_by_trees(roles, test_size, max_depth, learning_rate, max_features):
    train, test, _ = get_data(roles, test_size)
    x_tr, y_tr = train[ALL_FEATURES], train["True Role"]
    x_te, y_te = test[ALL_FEATURES], test["True Role"].to_numpy()
    rows = []
    for n in TREE_COUNTS:
        scores = [
            RandomForestClassifier(
                n_estimators=n,
                max_depth=max_depth,
                max_features=max_features,
                random_state=seed,
            )
            .fit(x_tr, y_tr)
            .score(x_te, y_te)
            for seed in range(RF_SEEDS)
        ]
        rows.append(
            {"Trees": n, "Model": "Random forest", "Test accuracy": np.mean(scores)}
        )
    # Boosting adds trees one by one: one fit gives the score after every stage
    gb = GradientBoostingClassifier(
        n_estimators=max(TREE_COUNTS),
        learning_rate=learning_rate,
        max_depth=3,
        random_state=0,
    ).fit(x_tr, y_tr)
    for n, pred in enumerate(gb.staged_predict(x_te), 1):
        if n in TREE_COUNTS:
            rows.append(
                {
                    "Trees": n,
                    "Model": "Gradient boosting",
                    "Test accuracy": np.mean(pred == y_te),
                }
            )
    tree_scores = [
        DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
        .fit(x_tr, y_tr)
        .score(x_te, y_te)
        for seed in range(RF_SEEDS)
    ]
    return pd.DataFrame(rows), float(np.mean(tree_scores))


# --- Sidebar ---
st.session_state.setdefault("rf_n", 50)
with st.sidebar:
    st.title("🌲 From One Tree to a Forest")
    advanced = advanced_mode()
    roles = select_roles(key="rf_roles", default=ROLES)
    test_size = test_size_control()
    st.subheader("2. Ensemble")
    n_trees = st.select_slider(
        "Number of trees",
        TREE_COUNTS,
        key="rf_n",
        help=term("ensemble"),
    )
    max_depth, learning_rate, max_features = None, 0.1, "sqrt"
    if advanced:
        st.subheader("3. Advanced")
        depth_choice = st.select_slider(
            "Max depth of each tree (forest & single tree)",
            ["2", "3", "4", "6", "8", "unlimited"],
            value="unlimited",
            help="Shallow trees are simple; unlimited trees grow until every training "
            "player is classified correctly.",
        )
        max_depth = None if depth_choice == "unlimited" else int(depth_choice)
        max_features = st.radio(
            "Features each forest split may look at",
            ["sqrt", "all"],
            horizontal=True,
            help="sqrt: every split picks from a random subset of the features, which "
            "makes the trees more different from each other. all: every tree sees "
            "everything (bagging only).",
        )
        max_features = None if max_features == "all" else max_features
        learning_rate = st.select_slider(
            "Boosting learning rate",
            [0.01, 0.05, 0.1, 0.3, 1.0],
            value=0.1,
            help=term("boosting")
            + " The learning rate shrinks each new tree's correction.",
        )

if len(roles) < 2:  # noqa: PLR2004
    st.title("🌲 From One Tree to a Forest")
    st.warning("Please select at least **two** roles in the sidebar.")
    st.stop()

train, test, df = get_data(roles, test_size)
results, (gx, gy, grids) = fit_all(
    tuple(roles), test_size, n_trees, max_depth, learning_rate, max_features
)

# --- Main UI ---
st.title("🌲 From One Tree to a Forest")
page_intro(
    "A single decision tree is easy to read but fragile: small changes in the data "
    "can change it completely, and a deep tree memorises its training players. "
    "**Ensembles** combine many trees. A **random forest** grows hundreds of slightly "
    "different trees and lets them vote. **Gradient boosting** builds trees one after "
    "another, each one fixing the mistakes of the ones before.",
    [
        "Click **🌱 One tree**: compare the train and test accuracy of the single tree.",
        "Click **🌲 200 trees** and watch the forest's test accuracy and its smoother "
        "decision boundary.",
        "Look at the *feature importance*: which stats matter, and what happens to "
        "*Games*, a column of pure noise?",
    ],
)
st.markdown("**Try this:**")
preset_buttons(
    {
        "🌱 One tree": {"rf_n": 1},
        "🌳 10 trees": {"rf_n": 10},
        "🌲 200 trees": {"rf_n": 200},
    }
)

st.markdown(
    f"The models use **{len(ALL_FEATURES)} stats per player**: {', '.join(ALL_FEATURES)}. "
    "The extra stats are simulated from the yards, plus *Games*, which is random.",
)
cols = st.columns(3)
for col, (name, res) in zip(cols, results.items(), strict=True):
    with col:
        trees = f"{n_trees} tree{'s' if n_trees > 1 else ''}"
        label = name if name == "Single tree" else f"{name} ({trees})"
        metric_card(f"{label}: test accuracy", f"{res['test']:.1%}")
        st.caption(
            f"Train accuracy {res['train']:.1%} → gap "
            f"{res['train'] - res['test']:+.1%}",
        )
st.caption(
    "Every model gets the same training players and is scored on the same unseen "
    "test players. Trees grown without a depth limit always reach 100% on the "
    "training players, so only the test accuracy is informative.",
    help=term("test_set"),
)

# --- More trees ---
st.subheader("📈 Does adding trees help?")
curve, tree_acc = accuracy_by_trees(
    tuple(roles), test_size, max_depth, learning_rate, max_features
)
lines = (
    alt.Chart(curve)
    .mark_line(point=True)
    .encode(
        x=alt.X(
            "Trees:Q", scale=alt.Scale(type="log"), title="Number of trees (log scale)"
        ),
        y=alt.Y(
            "Test accuracy:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)
        ),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(
                domain=["Random forest", "Gradient boosting"],
                range=["#34d399", "#fbbf24"],
            ),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=["Model", "Trees", alt.Tooltip("Test accuracy:Q", format=".1%")],
    )
)
tree_line = (
    alt.Chart(pd.DataFrame({"y": [tree_acc], "label": ["Single tree"]}))
    .mark_rule(color="#94a3b8", strokeDash=[6, 4])
    .encode(y="y:Q", tooltip=[alt.Tooltip("y:Q", title="Single tree", format=".1%")])
)
current = (
    alt.Chart(pd.DataFrame({"x": [n_trees]}))
    .mark_rule(color="#f8fafc", opacity=0.5)
    .encode(x="x:Q")
)
st.altair_chart((lines + tree_line + current).properties(height=280), width="stretch")
st.caption(
    f"Grey dashed line: a single tree ({tree_acc:.1%}). The forest's accuracy is "
    f"averaged over {RF_SEEDS} random seeds. Averaging many different trees cancels out "
    "their individual mistakes, so the forest gets better quickly and then levels off. "
    "Unlike a deeper tree, more trees practically never make a forest overfit, it just "
    "gets slower.",
)

# --- Decision boundaries ---
st.subheader("🗺️ Decision boundaries: one tree vs. the forest")
st.caption(
    "For drawing, both models are refitted on rushing and receiving yards only "
    "(2 features), with the same settings.",
)
ix, iy = np.meshgrid(np.arange(GRID), np.arange(GRID))
colors = role_scale(roles)
x_scale = alt.Scale(domain=[0, float(gx[-1])], nice=False)
y_scale = alt.Scale(domain=[0, float(gy[-1])], nice=False)
c1, c2 = st.columns(2)
for col, name in zip((c1, c2), ("Single tree", "Random forest"), strict=True):
    grid_df = pd.DataFrame(
        {
            "x": gx[ix.ravel()],
            "x2": gx[ix.ravel() + 1],
            "y": gy[iy.ravel()],
            "y2": gy[iy.ravel() + 1],
            "Predicted": grids[name],
        },
    )
    background = (
        alt.Chart(grid_df)
        .mark_rect(opacity=0.35)
        .encode(
            x=alt.X("x:Q", scale=x_scale, title="Rushing yards"),
            x2="x2",
            y=alt.Y("y:Q", scale=y_scale, title="Receiving yards"),
            y2="y2",
            color=alt.Color("Predicted:N", scale=colors, legend=None),
        )
    )
    points = (
        alt.Chart(df)
        .mark_point(size=40, filled=True, stroke="#0f172a", strokeWidth=0.5)
        .encode(
            x=alt.X("Rush:Q", scale=x_scale),
            y=alt.Y("Rec:Q", scale=y_scale),
            color=alt.Color(
                "True Role:N",
                scale=colors,
                legend=alt.Legend(orient="bottom", columns=4),
            ),
            shape=alt.Shape(
                "Split:N",
                scale=alt.Scale(
                    domain=["Train", "Test"], range=["circle", "triangle-up"]
                ),
                legend=None,
            ),
            tooltip=["True Role", "Split"],
        )
    )
    title = (
        name
        if name == "Single tree"
        else f"Random forest ({n_trees} tree{'s' if n_trees > 1 else ''})"
    )
    col.altair_chart(
        (background + points).properties(height=360, title=title),
        width="stretch",
    )
st.caption(
    "A tree can only cut along the axes, so it builds boxes, and a deep tree draws "
    "extra boxes around single players. The forest averages many such box patterns: "
    "its boundary is smoother and follows the groups instead of individual players.",
)

# --- Feature importance ---
st.subheader("⭐ Which stats matter?")
imp = pd.DataFrame(
    [
        {"Feature": f, "Importance": float(v), "Model": name}
        for name in ("Random forest", "Gradient boosting")
        for f, v in zip(ALL_FEATURES, results[name]["importance"], strict=True)
    ],
)
st.altair_chart(
    alt.Chart(imp)
    .mark_bar()
    .encode(
        x=alt.X("Importance:Q", axis=alt.Axis(format=".0%")),
        y=alt.Y("Feature:N", sort="-x", title=None),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(
                domain=["Random forest", "Gradient boosting"],
                range=["#34d399", "#fbbf24"],
            ),
            legend=alt.Legend(orient="top", title=None),
        ),
        yOffset="Model:N",
        tooltip=["Model", "Feature", alt.Tooltip("Importance:Q", format=".1%")],
    )
    .properties(height=320),
    width="stretch",
)
games = {
    name: results[name]["importance"][ALL_FEATURES.index("Games")]
    for name in imp["Model"].unique()
}
st.caption(
    "Importance = how much a feature's splits reduced the impurity, summed over all "
    "trees (adds up to 100%). *Games* is random noise and gets only "
    f"{games['Random forest']:.1%} (forest) and {games['Gradient boosting']:.1%} "
    "(boosting): the trees found it useless. Correlated stats (yards and carries/"
    "targets) share the credit, so their individual importances are lower than "
    "their real usefulness.",
    help=term("feature_importance"),
)

st.subheader("🔎 Where does the forest go wrong?")
classification_report_section(test["True Role"], results["Random forest"]["test_pred"])

with st.expander("📚 Bagging vs. boosting in plain words"):
    st.markdown(
        """
- **Random forest (bagging):** every tree gets a random sample of the training players
  (some appear twice, some not at all) and, at every split, only a random subset of the
  stats. So all trees are a bit different. Each one overfits in its own way; the
  *majority vote* cancels the individual quirks out. Trees are grown independently,
  so this is easy to parallelise.
- **Gradient boosting:** trees are small and built *in sequence*. Each new tree is
  trained to fix the remaining errors of all trees so far, and its correction is shrunk
  by the *learning rate*. Often the most accurate method on tables of data, but with
  too many trees or a high learning rate it can overfit.
""",
    )

takeaway(
    "One deep tree memorises; many different trees voting together generalise. "
    "Random forests and gradient boosting are among the strongest models for tabular "
    "data, and feature importance tells you which inputs they actually use.",
)
