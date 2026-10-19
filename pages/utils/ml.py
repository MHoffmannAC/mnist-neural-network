"""Synthetic NFL player data plus shared helpers for the UML / SML pages."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages.utils.ui import metric_card, term

FEATURES = ["Rush", "Rec"]
# Extra stats for pages that need more than two features (PCA, Random Forest)
EXTRA_FEATURES = ["Carries", "Targets", "Rush TD", "Rec TD", "Games"]
# One fixed colour per role, so a role looks the same on every page and selection
ROLE_COLORS = {
    "Outside WR": "#4e79a7",
    "Slot WR": "#76b7b2",
    "RB (Pure)": "#e15759",
    "RB (Hybrid)": "#f28e2b",
    "Tight End": "#59a14f",
    "QB (Pocket)": "#b07aa1",
    "QB (Dual-Threat)": "#edc948",
}


def role_scale(roles) -> alt.Scale:
    """Altair colour scale with the fixed colour of each selected role."""
    roles = list(roles)
    return alt.Scale(domain=roles, range=[ROLE_COLORS[r] for r in roles])


@st.cache_data(max_entries=16)
def generate_ml_data(selected_groups, extra_features=False):
    """Simulated season stats per role (fixed seed).

    `extra_features=True` adds the EXTRA_FEATURES columns. They are derived from the
    yards with their own random generator, so Rush/Rec stay identical either way.
    """
    np.random.seed(42)
    data = []

    # 1. Outside Wide Receivers: Very High Receiving, Near-Zero Rushing
    if "Outside WR" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(5, 5, 40),
                    "Rec": np.random.normal(1100, 100, 40),
                    "True Role": "Outside WR",
                },
            ),
        )

    # 2. Slot Receivers: High Receiving, Some Rushing (Jet Sweeps)
    if "Slot WR" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(80, 40, 35),
                    "Rec": np.random.normal(850, 120, 35),
                    "True Role": "Slot WR",
                },
            ),
        )

    # 3. Running Backs (Pure): High Rushing, Low Receiving
    if "RB (Pure)" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(1100, 120, 30),
                    "Rec": np.random.normal(150, 60, 30),
                    "True Role": "RB (Pure)",
                },
            ),
        )

    # 4. Running Backs (Hybrid): High Rushing, Med Receiving
    if "RB (Hybrid)" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(850, 150, 30),
                    "Rec": np.random.normal(450, 100, 30),
                    "True Role": "RB (Hybrid)",
                },
            ),
        )

    # 5. Tight Ends: Medium of both
    if "Tight End" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(25, 15, 30),
                    "Rec": np.random.normal(650, 120, 30),
                    "True Role": "Tight End",
                },
            ),
        )

    # 6. Traditional Quarterbacks: Low Rushing, Zero Receiving
    if "QB (Pocket)" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(50, 30, 25),
                    "Rec": np.random.normal(0, 2, 25),
                    "True Role": "QB (Pocket)",
                },
            ),
        )

    # 7. Dual-Threat Quarterbacks: High Rushing Outliers, Zero Receiving
    if "QB (Dual-Threat)" in selected_groups:
        data.append(
            pd.DataFrame(
                {
                    "Rush": np.random.normal(800, 100, 15),
                    "Rec": np.random.normal(0, 2, 15),
                    "True Role": "QB (Dual-Threat)",
                },
            ),
        )

    if not data:
        return pd.DataFrame(columns=["Rush", "Rec", "True Role"])

    df = pd.concat(data).reset_index(drop=True)
    df[["Rush", "Rec"]] = df[["Rush", "Rec"]].clip(lower=0)
    if extra_features:
        df = add_extra_features(df)
    return df


def add_extra_features(df):
    """Carries/targets/touchdowns follow the yards (with noise); Games is pure noise."""
    rng = np.random.default_rng(7)
    n = len(df)
    is_qb = df["True Role"].str.startswith("QB").to_numpy()
    df = df.copy()
    df["Carries"] = df["Rush"] / rng.normal(4.4, 0.6, n)
    # QBs aren't targeted; everyone else catches ~65% of their targets at ~12 yds/catch
    df["Targets"] = np.where(is_qb, 0, df["Rec"] / rng.normal(7.8, 1.2, n))
    df["Rush TD"] = rng.poisson(df["Rush"] / 110)
    df["Rec TD"] = rng.poisson(df["Rec"] / 130)
    df["Games"] = rng.integers(10, 18, n)
    df[EXTRA_FEATURES] = df[EXTRA_FEATURES].clip(lower=0).round()
    return df


ROLES = (
    "Outside WR",
    "Slot WR",
    "RB (Pure)",
    "RB (Hybrid)",
    "Tight End",
    "QB (Pocket)",
    "QB (Dual-Threat)",
)


DEFAULT_ROLES = ["Outside WR", "RB (Pure)", "QB (Pocket)", "Tight End"]
# Roles whose stats overlap: the data set where overfitting becomes visible
OVERLAP_ROLES = ["Slot WR", "Tight End", "RB (Pure)", "RB (Hybrid)"]


def select_roles(key=None, default=None, help=None):  # noqa: A002
    """Role multiselect. With a `key`, presets can set the roles via session state."""
    st.subheader("1. Data Composition")
    default = list(default or DEFAULT_ROLES)
    if key is None:
        return st.multiselect(
            "Select Roles to include", list(ROLES), default=default, help=help
        )
    st.session_state.setdefault(key, default)
    return st.multiselect("Select Roles to include", list(ROLES), key=key, help=help)


# --- Supervised learning: honest evaluation ---
def test_size_control(default=0.3) -> float:
    """Sidebar slider for the share of players held back for testing."""
    return st.slider(
        "Test set size",
        0.1,
        0.5,
        default,
        0.05,
        help=term("test_set"),
    )


def split_players(df, test_size, seed=42):
    """Stratified train/test split. Adds a 'Split' column ('Train' / 'Test')."""
    from sklearn.model_selection import train_test_split  # noqa: PLC0415

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=test_size,
        random_state=seed,
        stratify=df["True Role"],
    )
    df = df.copy()
    df["Split"] = "Train"
    df.loc[test_idx, "Split"] = "Test"
    return df.loc[train_idx], df.loc[test_idx], df


def score_cards(train_score, test_score, label="Accuracy", fmt="{:.1%}") -> None:
    """Train vs. test score side by side, with a plain-language verdict on the gap."""
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card(f"Train {label}", fmt.format(train_score))
    with c2:
        metric_card(f"Test {label}", fmt.format(test_score), "color:#f472b6;")
    with c3:
        metric_card("Gap (train − test)", fmt.format(train_score - test_score))
    gap = train_score - test_score
    # Check underfitting first: a weak model can also show a gap
    if label == "Accuracy" and test_score < 0.75 and train_score < 0.85:  # noqa: PLR2004
        st.info(
            "🤏 Both scores are low: the model may be too simple for the data "
            "(*underfitting*), or the roles overlap too much.",
        )
    elif gap > 0.05:  # noqa: PLR2004
        st.warning(
            "📉 **Overfitting:** the model is clearly better on the players it was "
            "trained on than on new ones. It has memorised details of the training "
            "set. Try a simpler model.",
        )
    st.caption(
        "Only the **test** score tells you how well the model works on players it "
        "has never seen. The train score is always too optimistic.",
    )


def confusion_matrix_chart(y_true, y_pred, labels: list[str]) -> alt.Chart:
    """Heatmap of true vs. predicted class; y_true / y_pred are integer indices into labels."""
    n = len(labels)
    counts = np.zeros((n, n), dtype=int)
    np.add.at(counts, (np.asarray(y_true), np.asarray(y_pred)), 1)
    df = pd.DataFrame(
        [
            {
                "True": labels[t],
                "Predicted": labels[p],
                "Count": counts[t, p],
                "Correct": t == p,
            }
            for t in range(n)
            for p in range(n)
        ],
    )
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=-40)),
        y=alt.Y("True:N", sort=labels),
    )
    # Off-diagonal cells (the mistakes) get their own colour scale so they stay visible
    cells = base.mark_rect().encode(
        color=alt.condition(
            "datum.Correct",
            alt.value("#065f46"),
            alt.Color("Count:Q", scale=alt.Scale(scheme="reds"), legend=None),
        ),
        tooltip=["True", "Predicted", "Count"],
    )
    text = base.mark_text(fontSize=11).encode(
        text=alt.condition("datum.Count > 0", "Count:Q", alt.value("")),
        color=alt.value("#f8fafc"),
    )
    return (cells + text).properties(height=max(200, 45 * n))


def classification_report_section(y_true, y_pred, title="test players") -> None:
    """Confusion matrix and per-role precision / recall for string labels."""
    from sklearn.metrics import precision_recall_fscore_support  # noqa: PLC0415

    y_true, y_pred = pd.Series(y_true).to_numpy(), pd.Series(y_pred).to_numpy()
    labels = [r for r in ROLES if r in set(y_true) | set(y_pred)]
    index = {r: i for i, r in enumerate(labels)}
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown(
            f"**Confusion matrix** ({len(y_true)} {title})",
            help=term("confusion_matrix"),
        )
        st.altair_chart(
            confusion_matrix_chart(
                [index[v] for v in y_true],
                [index[v] for v in y_pred],
                labels,
            ),
            width="stretch",
        )
    with c2:
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
        st.markdown("**Per role**", help=term("precision") + " " + term("recall"))
        st.dataframe(
            pd.DataFrame(
                {
                    "Role": labels,
                    "Precision": precision,
                    "Recall": recall,
                    "F1": f1,
                    "Players": support,
                },
            ).style.format({"Precision": "{:.0%}", "Recall": "{:.0%}", "F1": "{:.0%}"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "**Precision:** of all players the model *called* a Tight End, how many "
            "really are one? **Recall:** of all real Tight Ends, how many did the "
            "model find? A role with low values is the one the model confuses.",
        )


# --- Unsupervised learning: choosing hyperparameters ---
@st.cache_data(max_entries=16, show_spinner=False)
def k_selection_scores(x, method="kmeans", k_max=8, seed=42):
    """Elbow score (KMeans inertia or GMM BIC) and silhouette for K = 2..k_max."""
    from sklearn.cluster import KMeans  # noqa: PLC0415
    from sklearn.metrics import silhouette_score  # noqa: PLC0415
    from sklearn.mixture import GaussianMixture  # noqa: PLC0415

    rows = []
    for k in range(2, min(k_max, len(x) - 1) + 1):
        if method == "gmm":
            model = GaussianMixture(k, random_state=seed).fit(x)
            labels, elbow = model.predict(x), model.bic(x)
        else:
            model = KMeans(k, n_init=10, random_state=seed).fit(x)
            labels, elbow = model.labels_, model.inertia_
        sil = silhouette_score(x, labels) if len(set(labels)) > 1 else np.nan
        rows.append({"K": k, "Elbow": elbow, "Silhouette": sil})
    return pd.DataFrame(rows)


def k_selection_section(x, current_k, method="kmeans") -> None:
    """Elbow and silhouette charts for choosing K, with the current K highlighted."""
    scores = k_selection_scores(np.asarray(x, dtype=float), method)
    if scores.empty:
        return
    elbow_title, elbow_help = (
        ("BIC (lower is better)", term("bic"))
        if method == "gmm"
        else ("Inertia (within-cluster spread)", term("inertia"))
    )
    best = int(scores.loc[scores["Silhouette"].idxmax(), "K"])
    scores["Current"] = scores["K"] == current_k
    c1, c2 = st.columns(2)
    for col, field, title, help_text in (
        (c1, "Elbow", elbow_title, elbow_help),
        (c2, "Silhouette", "Silhouette (higher is better)", term("silhouette")),
    ):
        base = alt.Chart(scores).encode(
            x=alt.X("K:O", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False)),
            tooltip=["K", alt.Tooltip(f"{field}:Q", format=",.3f")],
        )
        chart = base.mark_line(color="#60a5fa", point=True) + base.transform_filter(
            "datum.Current",
        ).mark_point(size=250, color="#f472b6", filled=True)
        col.markdown(f"**{title}**", help=help_text)
        col.altair_chart(chart.properties(height=220), width="stretch")
    elbow_hint = (
        "Look for the K where the BIC stops dropping much."
        if method == "gmm"
        else "Look for the *elbow*: the K after which adding clusters barely reduces "
        "the spread."
    )
    st.caption(
        f"Pink dot = your current K. {elbow_hint} The silhouette is highest at "
        f"**K = {best}** here. Both are hints, not rules: the true number of roles "
        "may differ when roles overlap.",
    )


def k_distance_section(x, min_samples, eps, unit="yards") -> None:
    """Sorted distance to the k-th nearest neighbour, the classic aid for choosing eps."""
    from sklearn.neighbors import NearestNeighbors  # noqa: PLC0415

    x = np.asarray(x, dtype=float)
    k = min(min_samples, len(x) - 1)
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)
    kth = np.sort(dist[:, k])
    df = pd.DataFrame({"Player (sorted)": np.arange(len(kth)), "Distance": kth})
    line = (
        alt.Chart(df)
        .mark_line(color="#60a5fa")
        .encode(
            x="Player (sorted):Q",
            y=alt.Y(
                "Distance:Q", title=f"Distance to {k}th nearest neighbour ({unit})"
            ),
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"eps": [eps]}))
        .mark_rule(color="#f472b6", strokeDash=[6, 4], strokeWidth=2)
        .encode(y="eps:Q")
    )
    st.altair_chart((line + rule).properties(height=240), width="stretch")
    noise_share = float(np.mean(kth > eps))
    st.caption(
        f"Every player, sorted by how far away their {k}th nearest neighbour is. "
        "Players in dense groups are on the flat left part; outliers shoot up on the "
        f"right. Pick **eps** (pink line) near the *knee* where the curve bends up. "
        f"With eps = {eps:g}, about {noise_share:.0%} of players lie above the line "
        "and are candidates for noise.",
    )


def cluster_match_section(true_roles, clusters, algo="the algorithm", note="") -> None:
    """Adjusted Rand index + crosstab: how well do the clusters match the real roles?

    Integer cluster ids become "Cluster i"; -1 (DBSCAN noise) becomes "Noise".
    """
    from sklearn.metrics import adjusted_rand_score  # noqa: PLC0415

    true_roles, clusters = (
        pd.Series(true_roles).to_numpy(),
        pd.Series(clusters).to_numpy(),
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        ari = adjusted_rand_score(true_roles, clusters)
        metric_card("Match with real roles (ARI)", f"{ari:.2f}")
        st.caption(
            "Adjusted Rand Index: 1 = the clusters are exactly the real roles, 0 = no "
            "better than random grouping. Cluster numbers don't matter, only who ends "
            f"up together. {note}",
        )
    with c2:
        crosstab = pd.crosstab(pd.Series(true_roles, name="True Role"), clusters)
        if np.issubdtype(crosstab.columns.dtype, np.integer):
            crosstab.columns = [
                "Noise" if c == -1 else f"Cluster {c}" for c in crosstab.columns
            ]
        st.dataframe(crosstab, width="stretch")
        st.caption(
            f"Rows: real roles. Columns: what {algo} found. A perfect match has one "
            f"big number per row and column. {algo} never sees the roles; we only use "
            "them to check it.",
        )
