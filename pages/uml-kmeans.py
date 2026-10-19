import altair as alt
import numpy as np
import streamlit as st

from pages.utils.ml import (
    FEATURES,
    cluster_match_section,
    generate_ml_data,
    k_selection_section,
    role_scale,
    select_roles,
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

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="K-Means NFL Playground")
apply_base_css("blue")

CLUSTER_COLORS = [
    "#10b981",
    "#3b82f6",
    "#f59e0b",
    "#ef4444",
    "#a78bfa",
    "#ec4899",
    "#06b6d4",
    "#84cc16",
]
INIT_OPTIONS = ["Random players", "All in one corner (bad start)"]


# --- K-Means Logic Helpers ---
def get_initial_centroids(df, k, init):
    if init == INIT_OPTIONS[1]:
        # The k players with the most rushing yards: all centres start among the RBs.
        # With the default 4 roles this ends with ARI ~0.24 (vs. ~0.95 normally).
        start = df.nlargest(k, "Rush")
    else:
        start = df.sample(k)
    return start[FEATURES].reset_index(drop=True)


def assign_clusters(df, centroids):
    dists = np.sqrt(
        ((df[FEATURES].to_numpy()[:, np.newaxis] - centroids.to_numpy()) ** 2).sum(
            axis=2,
        ),
    )
    return np.argmin(dists, axis=1)


def compute_new_centroids(df, k):
    # Reindex keeps clusters that lost all their points (they keep their old centre)
    return df.groupby("Cluster")[FEATURES].mean().reindex(range(k))


def reset_state(df, k, init):
    st.session_state.km_df = df.copy()
    st.session_state.km_df["Cluster"] = -1
    st.session_state.km_centroids = get_initial_centroids(df, k, init)
    st.session_state.km_iteration = 0
    st.session_state.km_phase = "Assign"
    st.session_state.km_converged = False


def step(k):
    """One half-iteration: assign players to centres, or move centres to their players."""
    if st.session_state.km_converged:
        return
    df = st.session_state.km_df
    if st.session_state.km_phase == "Assign":
        df["Cluster"] = assign_clusters(df, st.session_state.km_centroids)
        st.session_state.km_phase = "Update"
        return
    old = st.session_state.km_centroids.copy()
    st.session_state.km_centroids = compute_new_centroids(df, k).combine_first(old)
    st.session_state.km_iteration += 1
    st.session_state.km_phase = "Assign"
    if np.allclose(old.to_numpy(), st.session_state.km_centroids.to_numpy(), atol=1e-2):
        st.session_state.km_converged = True


def inertia(df, centroids):
    total = 0.0
    for i, center in centroids.iterrows():
        pts = df.loc[df["Cluster"] == i, FEATURES].to_numpy()
        total += float(np.sum((pts - center.to_numpy()) ** 2))
    return total


# --- Sidebar ---
st.session_state.setdefault("km_k", 4)
st.session_state.setdefault("km_init", INIT_OPTIONS[0])

with st.sidebar:
    st.title("⚙️ Configuration")
    advanced = advanced_mode()
    selected_roles = select_roles()

    st.subheader("2. Hyperparameters")
    k = st.slider(
        "Number of Clusters (K)",
        2,
        8,
        key="km_k",
        help="How many groups K-Means should look for. You have to choose it upfront; "
        "the section *How many clusters?* below helps.",
    )
    init = INIT_OPTIONS[0]
    if advanced:
        init = st.selectbox(
            "Starting centres",
            INIT_OPTIONS,
            key="km_init",
            help="Where the centres start. K-Means only finds the nearest good "
            "solution, so a bad start can lead to a bad result.",
        )

if not selected_roles:
    st.title("🏈 K-Means NFL Playground")
    st.warning(
        "Please select at least one player group in the sidebar to generate data.",
    )
    st.stop()

data = generate_ml_data(selected_roles)
k = min(k, len(data))
config = {"k": k, "roles": sorted(selected_roles), "init": init}
if st.session_state.get("km_config") != config:
    st.session_state.km_config = config
    reset_state(data, k, init)

# --- Main Layout ---
st.title("🏈 K-Means NFL Playground")
page_intro(
    "K-Means sorts players into **K groups** without being told their roles. It "
    "repeats two simple steps: **assign** every player to the nearest centre (✚), then "
    "**move** each centre to the average of its players. When the centres stop "
    "moving, it is done.",
    [
        "Press **Next Step** a few times and watch the centres walk into the groups.",
        "Try **K too small**, **K just right** and **K too big** below. Which one "
        "matches the real roles best (see *Clusters vs. real roles*)?",
        "Use the elbow and silhouette charts in *How many clusters?* to pick K "
        "without peeking at the roles.",
        "Press **New starting centres** and run to the end several times: about one "
        "random start in three gets stuck in a worse grouping (check the ARI).",
        "Advanced mode: try the **bad start** preset. Does K-Means still find the roles?",
    ],
)
st.markdown("**Try this** (with the default 4 roles):")
presets = {
    "K too small (2)": {"km_k": 2, "km_init": INIT_OPTIONS[0]},
    "K just right (4)": {"km_k": 4, "km_init": INIT_OPTIONS[0]},
    "K too big (7)": {"km_k": 7, "km_init": INIT_OPTIONS[0]},
}
if advanced:
    presets["Bad start (K=4)"] = {"km_k": 4, "km_init": INIT_OPTIONS[1]}
preset_buttons(presets)

col_plot, col_info = st.columns([3, 1])

# --- Control Logic ---
with col_info:
    st.markdown("### Controls")
    if st.session_state.km_converged:
        st.success("✅ Converged: the centres stopped moving.")
    else:
        st.info(f"Next step: **{st.session_state.km_phase}**")

    if st.button("Next Step ➡️", disabled=st.session_state.km_converged):
        step(k)
        st.rerun()
    if st.button("⏩ Run to the end", disabled=st.session_state.km_converged):
        for _ in range(200):
            step(k)
            if st.session_state.km_converged:
                break
        st.rerun()
    if st.button("♻️ New starting centres"):
        reset_state(data, k, init)
        st.rerun()

    st.markdown("---")
    metric_card("Iteration", f"{st.session_state.km_iteration}")
    if st.session_state.km_iteration > 0:
        st.markdown("<br>", unsafe_allow_html=True)
        metric_card(
            "Inertia",
            f"{inertia(st.session_state.km_df, st.session_state.km_centroids):,.0f}",
        )
        st.caption(term("inertia"))

# --- Plotting ---
with col_plot:
    plot_df = st.session_state.km_df.copy()
    plot_df["Cluster_Label"] = plot_df["Cluster"].apply(
        lambda x: f"Cluster {x}" if x >= 0 else "Unassigned",
    )
    points = (
        alt.Chart(plot_df)
        .mark_circle(size=80, opacity=0.75)
        .encode(
            x=alt.X("Rush:Q", title="Rushing Yards"),
            y=alt.Y("Rec:Q", title="Receiving Yards"),
            color=alt.Color(
                "Cluster_Label:N",
                scale=alt.Scale(
                    domain=[*(f"Cluster {i}" for i in range(k)), "Unassigned"],
                    range=[*CLUSTER_COLORS[:k], "#64748b"],
                ),
                title="Assigned Group",
            ),
            tooltip=["True Role", "Rush", "Rec", "Cluster_Label"],
        )
    )
    centroid_df = st.session_state.km_centroids.copy()
    centroid_df["Cluster_Label"] = [f"Cluster {i}" for i in centroid_df.index]
    centers = (
        alt.Chart(centroid_df)
        .mark_point(size=500, shape="cross", strokeWidth=5, color="white", fill="black")
        .encode(x="Rush:Q", y="Rec:Q", tooltip=["Cluster_Label", "Rush", "Rec"])
    )
    st.altair_chart(
        (points + centers).properties(height=520).interactive(),
        width="stretch",
    )
    with st.expander("👀 Peek: the real roles"):
        st.altair_chart(
            alt.Chart(plot_df)
            .mark_circle(size=60, opacity=0.8)
            .encode(
                x=alt.X("Rush:Q", title="Rushing Yards"),
                y=alt.Y("Rec:Q", title="Receiving Yards"),
                color=alt.Color(
                    "True Role:N",
                    scale=role_scale(selected_roles),
                    title="Real Role",
                ),
                tooltip=["True Role", "Rush", "Rec"],
            )
            .properties(height=320),
            width="stretch",
        )
        st.caption("K-Means never sees these labels. We only use them to check it.")

# --- Clusters vs. real roles ---
st.header("🎯 Clusters vs. real roles")
if st.session_state.km_iteration > 0:
    table_df = st.session_state.km_df[st.session_state.km_df["Cluster"] != -1]
    cluster_match_section(table_df["True Role"], table_df["Cluster"], "K-Means")
else:
    st.caption(
        "Run at least one full iteration to compare the clusters with the roles."
    )

# --- How many clusters? ---
st.header("🔢 How many clusters?")
st.write(
    "In real life we don't know the roles, so how do we choose K? We run K-Means for "
    "every K from 2 to 8 and compare two scores.",
)
k_selection_section(data[FEATURES], k, "kmeans")

takeaway(
    "K-Means needs you to choose K, and it only finds round groups of similar size "
    "near where its centres start. The elbow and silhouette charts help choose K "
    "without labels, but overlapping roles (like Slot WR and Tight End) stay hard.",
)
