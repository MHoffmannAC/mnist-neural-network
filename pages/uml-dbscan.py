import altair as alt
import streamlit as st
from sklearn.cluster import DBSCAN

from pages.utils.ml import (
    FEATURES,
    cluster_match_section,
    generate_ml_data,
    k_distance_section,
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

st.set_page_config(layout="wide", page_title="DBSCAN NFL Playground")
apply_base_css("blue")

CLUSTER_COLORS = [
    "#10b981",
    "#3b82f6",
    "#f59e0b",
    "#a78bfa",
    "#ef4444",
    "#ec4899",
    "#06b6d4",
    "#84cc16",
]
NOISE = "Outlier (Noise)"

# --- Sidebar ---
st.session_state.setdefault("db_eps", 75)
st.session_state.setdefault("db_min_samples", 5)

with st.sidebar:
    st.title("⚙️ DBSCAN Settings")
    advanced = advanced_mode()
    selected_roles = select_roles()

    st.subheader("2. Hyperparameters")
    eps = st.slider(
        "Epsilon: neighbourhood radius (yards)",
        5,
        1000,
        step=5,
        key="db_eps",
        help=term("eps"),
    )
    min_samples = 5
    if advanced:
        min_samples = st.slider(
            "Min Samples",
            2,
            15,
            key="db_min_samples",
            help=term("min_samples"),
        )
    st.caption(
        "Rush and Rec are both measured in yards with a similar range, so we cluster "
        "the raw numbers. With features on very different scales you would "
        "standardise them first.",
        help=term("scaling"),
    )

# --- Main Layout ---
st.title("🛰️ DBSCAN NFL Playground")
page_intro(
    "DBSCAN finds clusters by **density**: a player with enough neighbours (*Min "
    "Samples*) within a radius (*Epsilon*) sits in a crowded area, and crowded areas "
    "that touch form one cluster. Players in empty space become **outliers**. You "
    "never say how many clusters to find.",
    [
        "Try the three Epsilon presets below and watch the number of clusters and "
        "outliers change.",
        "Use the *k-distance plot* in **How to pick Epsilon?** to find a good value "
        "without guessing.",
        "Add **QB (Dual-Threat)** to the roles: few players spread over a wide area. "
        "Do they become a cluster or noise?",
    ],
)
st.markdown("**Try this** (with the default 4 roles):")
preset_buttons(
    {
        "Epsilon too small (15)": {"db_eps": 15, "db_min_samples": 5},
        "Epsilon just right (75)": {"db_eps": 75, "db_min_samples": 5},
        "Epsilon too large (800)": {"db_eps": 800, "db_min_samples": 5},
    },
)

if not selected_roles:
    st.warning("Select roles in the sidebar to begin.")
    st.stop()

df = generate_ml_data(selected_roles).copy()
df["Cluster"] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(df[FEATURES])
n_clusters = len(set(df["Cluster"]) - {-1})
n_noise = int((df["Cluster"] == -1).sum())

m1, m2, m3 = st.columns(3)
with m1:
    metric_card("Clusters Found", f"{n_clusters}")
with m2:
    metric_card("Outliers (Noise)", f"{n_noise}")
with m3:
    metric_card("Total Players", f"{len(df)}")
st.markdown("<br>", unsafe_allow_html=True)

col_plot, col_info = st.columns([3, 1])
with col_plot:
    df["Cluster_Label"] = df["Cluster"].apply(
        lambda x: f"Cluster {x}" if x >= 0 else NOISE,
    )
    labels = [f"Cluster {i}" for i in range(n_clusters)]
    colors = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(n_clusters)]
    chart = (
        alt.Chart(df)
        .mark_circle(size=100, opacity=0.8, stroke="white", strokeWidth=0.5)
        .encode(
            x=alt.X("Rush:Q", title="Rushing Yards"),
            y=alt.Y("Rec:Q", title="Receiving Yards"),
            color=alt.Color(
                "Cluster_Label:N",
                scale=alt.Scale(domain=[*labels, NOISE], range=[*colors, "#475569"]),
                title="DBSCAN Result",
            ),
            tooltip=["True Role", "Rush", "Rec", "Cluster_Label"],
        )
        .properties(height=520)
        .interactive()
    )
    st.altair_chart(chart, width="stretch")

with col_info:
    st.markdown("### How to read this")
    st.markdown(
        "- **Coloured points** belong to a dense cluster.\n"
        "- **Grey points** are **noise**: not enough neighbours within Epsilon.\n"
        f"- Epsilon = **{eps} yards**: two players closer than that count as "
        "neighbours.",
    )
    if n_noise > 0:
        st.markdown("**Outliers by real role**")
        noise_df = df.loc[df["Cluster"] == -1, "True Role"].value_counts().reset_index()
        noise_df.columns = ["Role", "Count"]
        st.dataframe(noise_df, width="stretch", hide_index=True)
    with st.expander("👀 Peek: the real roles"):
        st.altair_chart(
            alt.Chart(df)
            .mark_circle(size=40, opacity=0.8)
            .encode(
                x=alt.X("Rush:Q", title="Rush"),
                y=alt.Y("Rec:Q", title="Rec"),
                color=alt.Color(
                    "True Role:N",
                    scale=role_scale(selected_roles),
                    legend=alt.Legend(orient="bottom", columns=1, title=None),
                ),
            )
            .properties(height=260),
            width="stretch",
        )

# --- Clusters vs. real roles ---
st.header("🎯 Clusters vs. real roles")
cluster_match_section(
    df["True Role"],
    df["Cluster"],
    "DBSCAN",
    "Noise counts as one extra group here.",
)

# --- How to pick eps? ---
st.header("📏 How to pick Epsilon?")
st.write(
    "For every player, measure the distance to its *(Min Samples − 1)*-th nearest "
    "neighbour (the player itself is the first of the Min Samples) and sort these "
    "distances. Inside dense groups they are small; at the "
    "edges they jump up. A good Epsilon sits where the curve bends upwards.",
)
st.caption(term("k_distance"))
k_distance_section(df[FEATURES], min_samples, eps)

takeaway(
    "DBSCAN finds the number of clusters by itself and flags outliers, but it hinges "
    "on Epsilon: too small and everything is noise, too large and everything merges "
    "into one blob. The k-distance plot gives a data-driven starting point.",
)
