import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

from pages.utils.ml import FEATURES, generate_ml_data, role_scale, select_roles
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    preset_buttons,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="Hierarchical Clustering NFL Playground")
apply_base_css("purple")

METHODS = {
    "ward": "Ward: merge the two clusters that add the least extra spread",
    "complete": "Complete: distance between the two *farthest* points",
    "average": "Average: average distance between all pairs of points",
    "single": "Single: distance between the two *closest* points",
}


@st.cache_data(max_entries=16, show_spinner=False)
def build_tree(roles, method, standardise):
    """Linkage matrix plus dendrogram coordinates (small arrays only)."""
    df = generate_ml_data(roles)
    x = df[FEATURES].to_numpy(dtype=float)
    if standardise:
        x = (x - x.mean(axis=0)) / x.std(axis=0)
    z = linkage(x, method)
    d = dendrogram(z, no_plot=True)
    return z, np.array(d["icoord"]), np.array(d["dcoord"]), np.array(d["leaves"])


def ordered_clusters(z, cut, leaves):
    """Cluster labels for a cut height, numbered 1..k from left to right in the dendrogram."""
    raw = fcluster(z, cut, criterion="distance")
    order = {}
    for leaf in leaves:
        order.setdefault(raw[leaf], len(order) + 1)
    return np.array([order[c] for c in raw])


def default_cut(z, k):
    """Height halfway between the merges that leave k and k-1 clusters."""
    n = len(z) + 1
    k = int(np.clip(k, 1, n))
    lo = z[-k, 2] if k <= n - 1 else 0.0
    hi = z[-k + 1, 2] if k > 1 else z[-1, 2] * 1.05
    return float((lo + hi) / 2)


def dendrogram_chart(icoord, dcoord, leaves, labels, cut, roles_of_leaves, colors):  # noqa: PLR0913
    """Altair dendrogram: links below the cut are coloured by their cluster."""
    segs = []
    for i, (xs, ys) in enumerate(zip(icoord, dcoord, strict=True)):
        # Any position under a link maps to a leaf of that subtree (leaves sit at 5, 15, ...)
        leaf_pos = int(np.clip(round((xs[1] - 5) / 10), 0, len(leaves) - 1))
        cluster = labels[leaves[leaf_pos]] if ys[1] <= cut else 0
        for j in range(3):
            segs.append(
                {
                    "x": xs[j],
                    "y": ys[j],
                    "x2": xs[j + 1],
                    "y2": ys[j + 1],
                    "Cluster": f"Cluster {cluster}" if cluster else "above cut",
                    "link": i,
                    "height": ys[1],
                },
            )
    seg_df = pd.DataFrame(segs)
    n_clusters = labels.max()
    cluster_names = [f"Cluster {c}" for c in range(1, n_clusters + 1)]
    x_scale = alt.Scale(domain=[0, 10 * len(leaves)], nice=False)
    lines = (
        alt.Chart(seg_df)
        .mark_rule(strokeWidth=1.5)
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y:Q", title="Merge distance"),
            y2="y2:Q",
            color=alt.Color(
                "Cluster:N",
                scale=alt.Scale(
                    domain=[*cluster_names, "above cut"],
                    range=[
                        *alt_scheme_colors(n_clusters),
                        "#64748b",
                    ],
                ),
                legend=None,
            ),
            tooltip=[alt.Tooltip("height:Q", title="Merged at", format=",.1f")],
        )
    )
    cut_rule = (
        alt.Chart(pd.DataFrame({"cut": [cut]}))
        .mark_rule(color="#f472b6", strokeDash=[6, 4], strokeWidth=2.5)
        .encode(y="cut:Q")
    )
    top = (lines + cut_rule).properties(height=320)
    strip_df = pd.DataFrame(
        {
            "x": 10 * np.arange(len(leaves)),
            "x2": 10 * np.arange(len(leaves)) + 10,
            "Role": roles_of_leaves,
        },
    )
    strip = (
        alt.Chart(strip_df)
        .mark_rect()
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_scale),
            x2="x2:Q",
            color=alt.Color(
                "Role:N",
                scale=colors,
                legend=alt.Legend(orient="bottom", title="True role (bottom strip)"),
            ),
            tooltip=["Role"],
        )
        .properties(height=18)
    )
    return alt.vconcat(top, strip, spacing=2).resolve_scale(color="independent")


def alt_scheme_colors(n):
    """First n colours of the categorical palette used for clusters (Set2, repeated)."""
    set2 = [
        "#66c2a5",
        "#fc8d62",
        "#8da0cb",
        "#e78ac3",
        "#a6d854",
        "#ffd92f",
        "#e5c494",
        "#b3b3b3",
    ]
    return [set2[i % len(set2)] for i in range(n)]


def cluster_scale(n):
    names = [f"Cluster {c}" for c in range(1, n + 1)]
    return alt.Scale(domain=names, range=alt_scheme_colors(n))


# --- Sidebar ---
PRESETS = {
    "🏰 Ward (compact groups)": {"hc_method": "ward", "hc_reset_cut": True},
    "📏 Complete linkage": {"hc_method": "complete", "hc_reset_cut": True},
    "⚖️ Average linkage": {"hc_method": "average", "hc_reset_cut": True},
    "🔗 Single linkage (chaining)": {"hc_method": "single", "hc_reset_cut": True},
}
st.session_state.setdefault("hc_method", "ward")

with st.sidebar:
    st.title("🌲 Hierarchical Clustering")
    advanced = advanced_mode()
    selected_roles = select_roles()
    st.subheader("2. Linkage")
    method = st.selectbox(
        "How to measure the distance between clusters",
        list(METHODS),
        key="hc_method",
        format_func=lambda m: m.capitalize(),
        help=term("linkage"),
    )
    st.caption(METHODS[method])
    standardise = False
    if advanced:
        st.subheader("3. Preprocessing")
        standardise = st.toggle(
            "Standardise features",
            value=False,
            help=term("scaling") + " Rush and Rec are both in yards, so it matters "
            "little here.",
        )

st.title("🌲 Hierarchical Clustering")
page_intro(
    "Start with every player as their own cluster. Then, again and again, merge the "
    "two closest clusters, until everyone is in one big cluster. The **dendrogram** "
    "records every merge and its distance. Cutting it at some height gives you the "
    "clusters, and you choose K *after* seeing the tree, not before.",
    [
        "Watch the first merges in *Step 1*: close players join first.",
        "Drag the **cut height** in *Step 2* and watch the number of clusters change.",
        "Press **🔗 Single linkage**: one giant cluster appears. Why? Compare with "
        "**🏰 Ward**.",
    ],
)
st.markdown("**Try this:**")
preset_buttons(PRESETS)

if len(selected_roles) < 2:  # noqa: PLR2004
    st.warning("Please select at least **two** roles in the sidebar.")
    st.stop()

roles = tuple(selected_roles)
df = generate_ml_data(roles)
x = df[FEATURES].to_numpy(dtype=float)
z, icoord, dcoord, leaves = build_tree(roles, method, standardise)
n = len(df)
colors = role_scale(selected_roles)

# --- Step 1: merging bottom-up ---
st.header("Step 1: Merge, merge, merge")
merges = st.slider(
    "Merges done",
    0,
    n - 1,
    min(n // 2, n - 1),
    help="Each merge joins the two closest clusters (by the chosen linkage).",
)
step_labels = (
    fcluster(z, n - merges, criterion="maxclust") if merges else np.arange(1, n + 1)
)
sizes = np.bincount(step_labels)
step_df = df.assign(
    Group=[f"G{c}" if sizes[c] > 1 else "alone" for c in step_labels],
)
c_step, c_step_text = st.columns([2, 1])
with c_step:
    st.altair_chart(
        alt.Chart(step_df)
        .mark_circle(size=70, opacity=0.9)
        .encode(
            x=alt.X("Rush:Q", title="Rushing yards"),
            y=alt.Y("Rec:Q", title="Receiving yards"),
            color=alt.condition(
                "datum.Group == 'alone'",
                alt.value("#475569"),
                alt.Color("Group:N", scale=alt.Scale(scheme="category20"), legend=None),
            ),
            tooltip=["True Role", "Group"],
        )
        .properties(height=340),
        width="stretch",
    )
with c_step_text:
    metric_card("Clusters left", f"{n - merges}")
    st.markdown("<br>", unsafe_allow_html=True)
    if merges:
        st.write(
            f"Merge #{merges} happened at distance **{z[merges - 1, 2]:,.1f}**. "
            "Grey players are still on their own.",
        )
    st.caption(
        "Early merges are cheap (neighbours that are almost identical). The last "
        "merges join big, distant groups and happen at large distances: that's why "
        "the top of the dendrogram has the tallest links.",
    )

# --- Step 2: the dendrogram and the cut ---
st.header("Step 2: Cut the tree")
cut_key = f"hc_cut_{method}_{standardise}_{'|'.join(roles)}"
if st.session_state.pop("hc_reset_cut", False) or cut_key not in st.session_state:
    st.session_state[cut_key] = default_cut(z, len(roles))
max_h = float(z[-1, 2]) * 1.05
st.session_state[cut_key] = float(np.clip(st.session_state[cut_key], 0.0, max_h))
cut = st.slider(
    "Cut height",
    0.0,
    max_h,
    key=cut_key,
    help=term("dendrogram") + " Every vertical link that crosses the cut line "
    "becomes one cluster.",
)
labels = ordered_clusters(z, cut, leaves)
k = int(labels.max())
roles_of_leaves = df["True Role"].to_numpy()[leaves]
st.altair_chart(
    dendrogram_chart(icoord, dcoord, leaves, labels, cut, roles_of_leaves, colors),
    width="stretch",
)
st.caption(
    "Each ∩-shaped link is one merge; its height is the merge distance. The pink "
    "line is your cut: links below it are coloured by the cluster they end up in. "
    "The strip at the bottom shows the true role of every player (leaf), so you can "
    "see whether the branches match the roles."
    + (
        " Ward heights are not plain yards but grow with the added spread."
        if method == "ward"
        else ""
    ),
)

# --- Step 3: the clusters ---
st.header("Step 3: The resulting clusters")
ari = adjusted_rand_score(df["True Role"], labels)
sil = silhouette_score(x, labels) if 1 < k < n else float("nan")
m1, m2, m3 = st.columns(3)
with m1:
    metric_card("Clusters at this cut", f"{k}")
with m2:
    metric_card("Match with true roles (ARI)", f"{ari:.2f}")
with m3:
    metric_card("Silhouette", "–" if np.isnan(sil) else f"{sil:.2f}")
st.caption(
    "**ARI** (adjusted Rand index): 1 = clusters match the true roles perfectly, "
    "0 = no better than random. The model never saw the roles; we only use them "
    "to check. " + term("silhouette"),
)
cluster_df = df.assign(Cluster=[f"Cluster {c}" for c in labels])
c_scatter, c_table = st.columns([1.4, 1])
with c_scatter:
    st.altair_chart(
        alt.Chart(cluster_df)
        .mark_circle(size=70, opacity=0.9)
        .encode(
            x=alt.X("Rush:Q", title="Rushing yards"),
            y=alt.Y("Rec:Q", title="Receiving yards"),
            color=alt.Color(
                "Cluster:N", scale=cluster_scale(k), legend=alt.Legend(orient="right")
            ),
            shape=alt.Shape("True Role:N", legend=alt.Legend(orient="right")),
            tooltip=["True Role", "Cluster"],
        )
        .properties(height=380)
        .interactive(),
        width="stretch",
    )
with c_table:
    st.markdown("**Which roles ended up in which cluster?**")
    st.dataframe(
        pd.crosstab(cluster_df["True Role"], cluster_df["Cluster"]),
        width="stretch",
    )
    sizes = np.bincount(labels)[1:]
    if method == "single" and k > 1 and sizes.max() > 0.5 * n:
        st.warning(
            f"🔗 **Chaining:** one cluster holds {sizes.max()} of {n} players. Single "
            "linkage only needs *one* close pair to merge two clusters, so groups "
            "connected by a trail of in-between players melt into one, while lone "
            "outliers stay separate clusters.",
        )

with st.expander("📚 Linkage methods compared"):
    rows = []
    for m in METHODS:
        z_m = build_tree(roles, m, standardise)[0]
        lab = fcluster(z_m, len(roles), criterion="maxclust")
        rows.append(
            {
                "Linkage": m.capitalize(),
                "ARI with true roles": adjusted_rand_score(df["True Role"], lab),
                "Largest cluster": int(np.bincount(lab).max()),
                "Smallest cluster": int(np.bincount(lab)[1:].min()),
            },
        )
    st.dataframe(
        pd.DataFrame(rows).style.format({"ARI with true roles": "{:.2f}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Each linkage cut into K = {len(roles)} clusters (the true number of roles). "
        "Ward, complete and average prefer compact, round groups; single linkage "
        "follows chains of nearby points.",
    )

takeaway(
    "Hierarchical clustering builds a whole family of clusterings at once, from "
    "every player alone to everyone together. The dendrogram shows where the big "
    "gaps are, which helps you choose K, and the linkage method decides what 'close' "
    "means for groups of points.",
)
