import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pages.utils.ml import (
    ROLES,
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
)

st.set_page_config(layout="wide", page_title="KNN NFL Playground")
apply_base_css("blue")

K_MAX = 40
GRID = 60  # decision-boundary resolution per axis


def build_model(k, scale, weights="uniform"):
    knn = KNeighborsClassifier(n_neighbors=k, weights=weights)
    return make_pipeline(StandardScaler(), knn) if scale else make_pipeline(knn)


def prepare(roles, test_size, rec_in_thousands):
    df = generate_ml_data(tuple(roles))
    rec_col = "Rec (1000s)" if rec_in_thousands else "Rec"
    if rec_in_thousands:
        df = df.assign(**{rec_col: df["Rec"] / 1000})
    train, test, df = split_players(df, test_size)
    return train, test, df, ["Rush", rec_col]


@st.cache_data(max_entries=16, show_spinner=False)
def accuracy_by_k(roles, test_size, rec_in_thousands, scale, weights):
    train, test, _, feats = prepare(roles, test_size, rec_in_thousands)
    rows = []
    for k in range(1, min(K_MAX, len(train)) + 1):
        model = build_model(k, scale, weights).fit(train[feats], train["True Role"])
        rows.append(
            {
                "k": k,
                "Set": "Train",
                "Accuracy": model.score(train[feats], train["True Role"]),
            }
        )
        rows.append(
            {
                "k": k,
                "Set": "Test",
                "Accuracy": model.score(test[feats], test["True Role"]),
            }
        )
    return pd.DataFrame(rows)


# --- Sidebar ---
for key, default in {"knn_k": 5, "knn_scale": False, "knn_units": False}.items():
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.title("👥 K-Nearest Neighbours")
    advanced = advanced_mode()
    roles = select_roles(
        key="knn_roles",
        default=ROLES,
        help="All seven roles by default: the overlapping ones make the choice of k matter.",
    )
    test_size = test_size_control()
    st.subheader("2. Model")
    k = st.slider(
        "k: number of neighbours that vote", 1, K_MAX, key="knn_k", help=term("knn")
    )
    weights = "uniform"
    if advanced:
        weights = st.radio(
            "Vote weights",
            ["uniform", "distance"],
            horizontal=True,
            help="uniform: every neighbour has one vote. distance: closer neighbours count more.",
        )
    st.subheader("3. Units & scaling")
    rec_in_thousands = st.toggle(
        "Measure receiving in *thousands* of yards",
        key="knn_units",
        help="Same information, different unit: 1,100 yards becomes 1.1.",
    )
    scale = st.toggle(
        "Standardise features (StandardScaler)", key="knn_scale", help=term("scaling")
    )

if len(roles) < 2:  # noqa: PLR2004
    st.title("👥 K-Nearest Neighbours")
    st.warning("Please select at least **two** roles in the sidebar.")
    st.stop()

train, test, df, feats = prepare(roles, test_size, rec_in_thousands)
rec_col = feats[1]
k = min(k, len(train))
model = build_model(k, scale, weights).fit(train[feats], train["True Role"])

# --- Main UI ---
st.title("👥 K-Nearest Neighbours: Ask the Most Similar Players")
page_intro(
    "KNN doesn't learn a formula at all. To classify a new player, it looks up the "
    "**k most similar players** in the training data (the closest points on the chart) "
    "and lets them vote. The only real choice is *k*, and how you measure *close*.",
    [
        "Click **k = 1**: the boundary gets jagged and the train accuracy is a perfect "
        "100%. Is the test accuracy just as good?",
        "Click **k = 30**: now the boundary is smooth but small groups get outvoted.",
        "Move the *new player* sliders and watch which neighbours get to vote.",
        "Click **📏 Change the unit** to measure receiving in thousands of yards. "
        "Nothing about the players changed, so why does KNN get worse?",
    ],
)
st.markdown("**Try this:**")
preset_buttons(
    {
        "k = 1 (memorise)": {"knn_k": 1, "knn_units": False, "knn_scale": False},
        "k = 8 (balanced)": {"knn_k": 8, "knn_units": False, "knn_scale": False},
        "k = 30 (too smooth)": {"knn_k": 30, "knn_units": False, "knn_scale": False},
        "📏 Change the unit": {"knn_k": 5, "knn_units": True, "knn_scale": False},
        "📏 + Standardise": {"knn_k": 5, "knn_units": True, "knn_scale": True},
    },
)

score_cards(
    model.score(train[feats], train["True Role"]),
    model.score(test[feats], test["True Role"]),
)

# --- Decision boundary + new player ---
col_chart, col_player = st.columns([2.2, 1])
with col_player:
    st.markdown("#### 🆕 A new player")
    rec_max = float(df[rec_col].max())
    new_rush = st.slider("Rushing yards", 0, int(df["Rush"].max()), 450, 10)
    new_rec_yards = st.slider("Receiving yards", 0, int(df["Rec"].max()), 500, 10)
    new_rec = new_rec_yards / 1000 if rec_in_thousands else new_rec_yards
    new_x = pd.DataFrame({"Rush": [new_rush], rec_col: [new_rec]})
    # Distances are measured in the model's (possibly scaled) feature space
    point = model[:-1].transform(new_x) if scale else new_x
    _, nn_idx = model[-1].kneighbors(point, n_neighbors=k)
    neighbours = train.iloc[nn_idx[0]]
    votes = neighbours["True Role"].value_counts()
    prediction = model.predict(new_x)[0]
    st.markdown(f"Prediction: **{prediction}**")
    st.dataframe(
        votes.rename("Votes").rename_axis("Role").reset_index(),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"The {k} closest training players (circled on the chart) vote. "
        + ("Closer ones count more." if weights == "distance" else "Majority wins."),
    )

with col_chart:
    rush_lo, rush_hi = 0.0, float(df["Rush"].max()) * 1.1
    rec_lo, rec_hi = 0.0, rec_max * 1.1
    gx = np.linspace(rush_lo, rush_hi, GRID + 1)
    gy = np.linspace(rec_lo, rec_hi, GRID + 1)
    cx, cy = np.meshgrid((gx[:-1] + gx[1:]) / 2, (gy[:-1] + gy[1:]) / 2)
    pred_grid = model.predict(pd.DataFrame({"Rush": cx.ravel(), rec_col: cy.ravel()}))
    ix, iy = np.meshgrid(np.arange(GRID), np.arange(GRID))
    grid_df = pd.DataFrame(
        {
            "x": gx[ix.ravel()],
            "x2": gx[ix.ravel() + 1],
            "y": gy[iy.ravel()],
            "y2": gy[iy.ravel() + 1],
            "Predicted": pred_grid,
        },
    )
    colors = role_scale(roles)
    x_scale = alt.Scale(domain=[rush_lo, rush_hi], nice=False)
    y_scale = alt.Scale(domain=[rec_lo, rec_hi], nice=False)
    y_title = "Receiving (1000s of yards)" if rec_in_thousands else "Receiving yards"
    background = (
        alt.Chart(grid_df)
        .mark_rect(opacity=0.3)
        .encode(
            x=alt.X("x:Q", scale=x_scale, title="Rushing yards"),
            x2="x2",
            y=alt.Y("y:Q", scale=y_scale, title=y_title),
            y2="y2",
            color=alt.Color("Predicted:N", scale=colors, legend=None),
        )
    )
    points = (
        alt.Chart(df)
        .mark_point(
            size=60, filled=True, opacity=0.95, stroke="#0f172a", strokeWidth=0.5
        )
        .encode(
            x=alt.X("Rush:Q", scale=x_scale),
            y=alt.Y(f"{rec_col}:Q", scale=y_scale),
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
                legend=alt.Legend(orient="bottom", title="Player set"),
            ),
            tooltip=[
                "True Role",
                "Split",
                alt.Tooltip("Rush:Q", format=".0f"),
                alt.Tooltip(f"{rec_col}:Q", format=",.3g"),
            ],
        )
    )
    links = pd.DataFrame(
        {
            "Rush": np.repeat(new_rush, k),
            rec_col: np.repeat(new_rec, k),
            "Rush2": neighbours["Rush"].to_numpy(),
            "Rec2": neighbours[rec_col].to_numpy(),
        },
    )
    link_layer = (
        alt.Chart(links)
        .mark_rule(color="#f8fafc", opacity=0.7)
        .encode(
            x=alt.X("Rush:Q", scale=x_scale),
            y=alt.Y(f"{rec_col}:Q", scale=y_scale),
            x2="Rush2:Q",
            y2="Rec2:Q",
        )
    )
    rings = (
        alt.Chart(neighbours)
        .mark_point(size=220, color="#f8fafc", strokeWidth=2)
        .encode(
            x=alt.X("Rush:Q", scale=x_scale), y=alt.Y(f"{rec_col}:Q", scale=y_scale)
        )
    )
    star = (
        alt.Chart(new_x)
        .mark_point(shape="diamond", size=300, filled=True, color="#f8fafc")
        .encode(
            x=alt.X("Rush:Q", scale=x_scale), y=alt.Y(f"{rec_col}:Q", scale=y_scale)
        )
    )
    st.altair_chart(
        (background + link_layer + points + rings + star).properties(height=460),
        width="stretch",
    )
    st.caption(
        "Background = what the model would predict for a player at that spot. "
        "Circles: training players, triangles: test players. The white diamond is your "
        "new player, linked to its neighbours.",
    )
    if rec_in_thousands and not scale:
        st.info(
            "📏 Look at the neighbours: they sit in a narrow **vertical band**. They "
            "have similar rushing yards, but their receiving can be anything. A "
            "difference of 500 receiving yards is now just 0.5, while 500 rushing yards "
            "is still 500, so KNN effectively ignores receiving. Switch on "
            "**Standardise** to give both features an equal say.",
        )

# --- Accuracy vs. k ---
st.subheader("📈 Which k is best?")
acc = accuracy_by_k(tuple(roles), test_size, rec_in_thousands, scale, weights)
best_k = int(
    acc[acc["Set"] == "Test"].sort_values("Accuracy", ascending=False).iloc[0]["k"]
)
lines = (
    alt.Chart(acc)
    .mark_line(point=True)
    .encode(
        x=alt.X("k:Q", title="k (neighbours)"),
        y=alt.Y("Accuracy:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Set:N",
            scale=alt.Scale(domain=["Train", "Test"], range=["#60a5fa", "#f472b6"]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=["k", "Set", alt.Tooltip("Accuracy:Q", format=".1%")],
    )
)
current = (
    alt.Chart(pd.DataFrame({"k": [k]}))
    .mark_rule(color="#f8fafc", strokeDash=[4, 4])
    .encode(x="k:Q")
)
st.altair_chart((lines + current).properties(height=260), width="stretch")
st.caption(
    f"Small k: every training player is its own neighbour, so the train accuracy is "
    f"(nearly) perfect but the boundary follows every outlier (*overfitting*). Large k: "
    f"the vote is dominated by big groups and small roles disappear (*underfitting*). "
    f"Here the best test accuracy is at **k = {best_k}** (dashed line = your k). With "
    "so few test players, a single player changes the test accuracy by a few percent, "
    "so don't over-read small wiggles.",
)

# --- Scaling explained ---
with st.expander("📏 Why scaling matters for KNN", expanded=rec_in_thousands):
    raw_scores, scaled_scores = [], []
    for thousands in (False, True):
        tr, te, _, f = prepare(roles, test_size, thousands)
        for sc, store in ((False, raw_scores), (True, scaled_scores)):
            m = build_model(k, sc, weights).fit(tr[f], tr["True Role"])
            store.append(m.score(te[f], te["True Role"]))
    c1, c2 = st.columns(2)
    with c1:
        metric_card("Yards / yards: not scaled", f"{raw_scores[0]:.0%}")
        metric_card(
            "Yards / 1000s of yards: not scaled",
            f"{raw_scores[1]:.0%}",
            "color:#f87171;",
        )
    with c2:
        metric_card("Yards / yards: standardised", f"{scaled_scores[0]:.0%}")
        metric_card(
            "Yards / 1000s of yards: standardised",
            f"{scaled_scores[1]:.0%}",
            "color:#34d399;",
        )
    st.markdown(
        f"""
Test accuracy with k = {k}. KNN measures *distance*, and distance adds up the differences
in every feature. If one feature is measured in big numbers and another in small ones, the
big one dominates, no matter which one is actually informative. Changing the unit of
receiving yards should not change who is similar to whom, but without scaling it does.

**Standardising** rescales every feature to mean 0 and spread 1, so the unit no longer
matters. Rule of thumb: always scale features for distance-based models (KNN, SVM, KMeans).
""",
    )

st.subheader("🔎 Where does KNN go wrong?")
classification_report_section(test["True Role"], model.predict(test[feats]))

takeaway(
    "KNN classifies by asking the most similar training examples. A small k memorises "
    "(perfect train score, worse test score), a large k over-smooths. And because it "
    "relies on distances, features must be on comparable scales.",
)
