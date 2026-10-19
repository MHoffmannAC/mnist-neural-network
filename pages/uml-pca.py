import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

from pages.utils.ml import (
    EXTRA_FEATURES,
    FEATURES,
    generate_ml_data,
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

st.set_page_config(layout="wide", page_title="PCA NFL Playground")
apply_base_css("purple")

ALL_FEATURES = FEATURES + EXTRA_FEATURES
FEATURE_INFO = {
    "Rush": "rushing yards",
    "Rec": "receiving yards",
    "Carries": "times the player ran with the ball",
    "Targets": "passes thrown to the player",
    "Rush TD": "rushing touchdowns",
    "Rec TD": "receiving touchdowns",
    "Games": "games played (random: unrelated to the role)",
}


@st.cache_data(max_entries=8, show_spinner=False)
def fit_pca(roles, features, standardise):
    """PCA on the selected roles/features. Returns only small arrays."""
    df = generate_ml_data(roles, extra_features=True)
    x = df[list(features)].to_numpy(dtype=float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0) if standardise else np.ones(x.shape[1])
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    pca = PCA().fit(z)
    return {
        "scores": pca.transform(z),
        "components": pca.components_,
        "ratio": pca.explained_variance_ratio_,
        "mean": mean,
        "scale": scale,
    }


def reconstruct(fit, k):
    """Back-project the first k components into the original units."""
    z_hat = fit["scores"][:, :k] @ fit["components"][:k]
    return z_hat * fit["scale"] + fit["mean"]


def describe_component(loadings, features, threshold=0.25):
    """Plain-language summary: which features push a component up / down."""
    pos = [f for f, w in zip(features, loadings, strict=True) if w > threshold]
    neg = [f for f, w in zip(features, loadings, strict=True) if w < -threshold]
    if pos and neg:
        return f"high **{', '.join(pos)}** vs. high **{', '.join(neg)}**"
    if pos or neg:
        return f"overall amount of **{', '.join(pos or neg)}**"
    return "no single feature dominates"


# --- Sidebar ---
PRESETS = {
    "✅ Standardised (recommended)": {"pca_scale": True, "pca_k": 2},
    "⚠️ Raw numbers (no scaling)": {"pca_scale": False, "pca_k": 2},
    "🗜️ Squeeze into 1 component": {"pca_scale": True, "pca_k": 1},
}
st.session_state.setdefault("pca_scale", True)
st.session_state.setdefault("pca_k", 2)

with st.sidebar:
    st.title("🧭 PCA Settings")
    advanced = advanced_mode()
    selected_roles = select_roles()
    st.subheader("2. Preprocessing")
    standardise = st.toggle(
        "Standardise features",
        key="pca_scale",
        help=term("standardisation"),
    )
    features = ALL_FEATURES
    if advanced:
        st.subheader("3. Features")
        features = st.multiselect(
            "Features used by PCA",
            ALL_FEATURES,
            default=ALL_FEATURES,
            help="Drop features to see how the components change. "
            "'Games' is random noise.",
        )

st.title("🧭 Principal Component Analysis (PCA)")
page_intro(
    "Every player now has **7 numbers** (yards, carries, targets, touchdowns, "
    "games). We can't plot 7 dimensions. PCA finds new axes, called *principal "
    "components*, that are combinations of the original features and capture as "
    "much of the players' spread as possible. Keep the first two and you get a 2D map "
    "of the data that loses surprisingly little.",
    [
        "Start with *Step 1*: on just two features, see how PCA finds the direction "
        "of largest spread.",
        "Press **⚠️ Raw numbers** and look at the loadings in *Step 4*: which features "
        "does PCA suddenly ignore?",
        "Press **🗜️ Squeeze into 1 component**: how much information survives in a "
        "single number per player?",
    ],
)
st.markdown("**Try this:**")
preset_buttons(PRESETS)

if len(selected_roles) < 2:  # noqa: PLR2004
    st.warning("Please select at least **two** roles in the sidebar.")
    st.stop()
if len(features) < 2:  # noqa: PLR2004
    st.warning("Please select at least **two** features.")
    st.stop()

roles = tuple(selected_roles)
df = generate_ml_data(roles, extra_features=True)
colors = role_scale(selected_roles)

# --- Step 1: the idea in 2D ---
st.header("Step 1: The idea on two features")
st.write(
    "Take only rushing and receiving yards. PCA looks for the line through the cloud "
    "along which the players are spread out the most: that line is **PC1**. "
    "Projecting every player onto it turns two numbers into one.",
)
fit2 = fit_pca(roles, tuple(FEATURES), standardise=False)
direction = fit2["components"][0]
center = fit2["mean"]
reach = 1.3 * np.abs(fit2["scores"][:, 0]).max()
axis_df = pd.DataFrame(
    {
        "Rush": center[0] + direction[0] * np.array([-reach, reach]),
        "Rec": center[1] + direction[1] * np.array([-reach, reach]),
    },
)
proj = center + np.outer(fit2["scores"][:, 0], direction)
proj_df = df[["Rush", "Rec", "True Role"]].assign(
    pRush=proj[:, 0],
    pRec=proj[:, 1],
)
show_proj = st.toggle("Show projections onto PC1", value=True)
domain_x = [min(df["Rush"].min(), proj[:, 0].min()) - 50, df["Rush"].max() + 100]
domain_y = [min(df["Rec"].min(), proj[:, 1].min()) - 50, df["Rec"].max() + 100]
sx = alt.Scale(domain=domain_x, nice=False)
sy = alt.Scale(domain=domain_y, nice=False)
layers = [
    alt.Chart(df)
    .mark_circle(size=60, opacity=0.85)
    .encode(
        x=alt.X("Rush:Q", scale=sx, title="Rushing yards"),
        y=alt.Y("Rec:Q", scale=sy, title="Receiving yards"),
        color=alt.Color("True Role:N", scale=colors, title="Role"),
        tooltip=[
            "True Role",
            alt.Tooltip("Rush:Q", format=".0f"),
            alt.Tooltip("Rec:Q", format=".0f"),
        ],
    ),
    alt.Chart(axis_df)
    .mark_line(color="#f8fafc", strokeWidth=2.5, clip=True)
    .encode(x=alt.X("Rush:Q", scale=sx), y=alt.Y("Rec:Q", scale=sy)),
]
if show_proj:
    layers.insert(
        0,
        alt.Chart(proj_df)
        .mark_rule(color="#64748b", opacity=0.5)
        .encode(x="Rush:Q", y="Rec:Q", x2="pRush:Q", y2="pRec:Q"),
    )
    layers.append(
        alt.Chart(proj_df)
        .mark_point(shape="diamond", size=30, filled=True, opacity=0.9)
        .encode(
            x=alt.X("pRush:Q", scale=sx),
            y=alt.Y("pRec:Q", scale=sy),
            color=alt.Color("True Role:N", scale=colors),
        ),
    )
c_plot, c_text = st.columns([2, 1])
c_plot.altair_chart(
    alt.layer(*layers).properties(height=420),
    width="stretch",
)
with c_text:
    metric_card("Spread captured by PC1", f"{fit2['ratio'][0]:.0%}")
    st.markdown("<br>", unsafe_allow_html=True)
    st.write(
        f"The white line is PC1. Each diamond is a player's projection onto it. "
        f"Along this single axis we keep **{fit2['ratio'][0]:.0%}** of the total "
        "spread; the rest (the grey distances to the line) is what PC2 would capture.",
    )
    rush_w, rec_w = direction
    if rush_w * rec_w < 0 and min(abs(rush_w), abs(rec_w)) > 0.25:  # noqa: PLR2004
        pc1_meaning = (
            "runs from *receivers* (lots of receiving yards) to *runners* (lots of "
            "rushing yards)"
        )
    elif min(abs(rush_w), abs(rec_w)) > 0.25:  # noqa: PLR2004
        pc1_meaning = "measures the total yards (rushing and receiving together)"
    else:
        main = "receiving" if abs(rec_w) > abs(rush_w) else "rushing"
        pc1_meaning = f"is almost just the {main} yards"
    st.caption(
        f"With the selected roles, PC1 {pc1_meaning}: the direction in which these "
        "players differ the most.",
    )

# --- Step 2: the full data ---
st.header("Step 2: Seven numbers per player")
st.dataframe(
    df[["True Role", *features]].head(8).style.format(precision=0),
    hide_index=True,
    width="stretch",
)
st.caption(
    " · ".join(f"**{f}**: {FEATURE_INFO[f]}" for f in features)
    + ". Simulated data: the extra stats are derived from the yards plus noise.",
)

fit = fit_pca(roles, tuple(features), standardise)
ratio, comps = fit["ratio"], fit["components"]
n_comp = len(ratio)
pcs = [f"PC{i + 1}" for i in range(n_comp)]

if not standardise:
    yard_idx = [features.index(f) for f in FEATURES if f in features]
    # Loadings are unit vectors, so squared loadings are each feature's share
    yard_share = (
        float(np.sum(comps[:2, yard_idx] ** 2) / 2) if len(yard_idx) == 2 else None  # noqa: PLR2004
    )
    st.warning(
        "⚠️ **Without standardisation**, yards (in the hundreds or thousands) have a "
        "far bigger spread than touchdowns or games (single digits). PCA chases "
        "spread, so the first components are almost pure yards"
        + (
            f" ({yard_share:.0%} of PC1 and PC2 comes from Rush and Rec)"
            if yard_share is not None
            else ""
        )
        + ". The other stats are practically ignored, just because of their units.",
    )

# --- Step 3: explained variance ---
st.header("Step 3: How much does each component capture?")
var_df = pd.DataFrame(
    {"Component": pcs, "Share": ratio, "Cumulative": np.cumsum(ratio)},
)
bars = (
    alt.Chart(var_df)
    .mark_bar(color="#a78bfa")
    .encode(
        x=alt.X("Component:N", sort=pcs, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Share:Q", title="Share of total spread", axis=alt.Axis(format=".0%")),
        tooltip=[
            "Component",
            alt.Tooltip("Share:Q", format=".1%"),
            alt.Tooltip("Cumulative:Q", format=".1%"),
        ],
    )
)
cum = (
    alt.Chart(var_df)
    .mark_line(color="#f472b6", point=True)
    .encode(
        x=alt.X("Component:N", sort=pcs),
        y=alt.Y("Cumulative:Q"),
    )
)
c_scree, c_scree_text = st.columns([2, 1])
c_scree.altair_chart((bars + cum).properties(height=280), width="stretch")
with c_scree_text:
    metric_card("PC1 + PC2 together", f"{ratio[:2].sum():.0%}")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "Bars: the share of the spread each component captures "
        "(its *explained variance*). Pink line: running total.",
        help=term("explained_variance"),
    )
    st.caption(
        "The components are sorted: PC1 always captures the most. When the bars "
        "drop off quickly, a few components describe the data well.",
    )

# --- Step 4: the map and the loadings ---
st.header("Step 4: The 2D map, and what its axes mean")
scores_df = pd.DataFrame(fit["scores"][:, :2], columns=["PC1", "PC2"]).assign(
    Role=df["True Role"].to_numpy(),
)
c_map, c_load = st.columns([1.3, 1])
with c_map:
    st.altair_chart(
        alt.Chart(scores_df)
        .mark_circle(size=60, opacity=0.85)
        .encode(
            x=alt.X("PC1:Q", title=f"PC1 ({ratio[0]:.0%} of spread)"),
            y=alt.Y("PC2:Q", title=f"PC2 ({ratio[1]:.0%} of spread)"),
            color=alt.Color("Role:N", scale=colors),
            tooltip=[
                "Role",
                alt.Tooltip("PC1:Q", format=".2f"),
                alt.Tooltip("PC2:Q", format=".2f"),
            ],
        )
        .properties(
            height=380,
            title=f"Every player, squeezed from {len(features)} numbers to 2",
        )
        .interactive(),
        width="stretch",
    )
    st.caption(
        "PCA never saw the roles, yet the roles form separate groups on the map. "
        "This is why PCA is often used before clustering or plotting.",
    )
with c_load:
    load_df = pd.DataFrame(
        [
            {"Component": pc, "Feature": f, "Loading": comps[i, j]}
            for i, pc in enumerate(pcs[:2])
            for j, f in enumerate(features)
        ],
    )
    st.altair_chart(
        alt.Chart(load_df)
        .mark_bar()
        .encode(
            y=alt.Y("Feature:N", sort=list(features), title=None),
            x=alt.X("Loading:Q", scale=alt.Scale(domain=[-1, 1])),
            color=alt.condition(
                "datum.Loading > 0",
                alt.value("#60a5fa"),
                alt.value("#f87171"),
            ),
            row=alt.Row("Component:N", title=None),
            tooltip=["Component", "Feature", alt.Tooltip("Loading:Q", format=".2f")],
        )
        .properties(height=150, title="Loadings: the recipe of each component"),
    )
    st.markdown(
        f"- **PC1** ≈ {describe_component(comps[0], features)}\n"
        f"- **PC2** ≈ {describe_component(comps[1], features)}",
    )
    st.caption(
        "A loading is the weight of a feature in the component. Big bars (either "
        "sign) matter; features with opposite signs pull the component in opposite "
        "directions.",
    )

# --- Step 5: reconstruction ---
st.header("Step 5: How much information do we lose?")
st.session_state.pca_k = min(st.session_state.pca_k, n_comp)
k = st.slider(
    "Components kept",
    1,
    n_comp,
    key="pca_k",
    help="Squeeze every player into this many numbers, then try to rebuild the "
    "original stats from them.",
)
recon = reconstruct(fit, k)
orig = df[list(features)].to_numpy(dtype=float)
m1, m2, m3 = st.columns(3)
with m1:
    metric_card("Numbers per player", f"{len(features)} → {k}")
with m2:
    metric_card("Spread kept", f"{ratio[:k].sum():.0%}")
with m3:
    rel_err = np.abs(recon - orig).mean(axis=0) / (orig.std(axis=0) + 1e-9)
    metric_card("Avg. error (in std devs)", f"{rel_err.mean():.2f}")
example = st.selectbox(
    "Example player",
    range(len(df)),
    format_func=lambda i: f"#{i} ({df['True Role'].iloc[i]})",
)
st.dataframe(
    pd.DataFrame(
        {"Original": orig[example], f"Rebuilt from {k} component(s)": recon[example]},
        index=features,
    ).T.style.format(precision=0),
    width="stretch",
)
st.caption(
    f"With {k} component(s) PCA keeps {ratio[:k].sum():.0%} of the spread. Features "
    "that the kept components don't describe (e.g. the random *Games* column) are "
    "rebuilt as roughly the average.",
)
if not standardise:
    st.caption(
        "⚠️ Unscaled, the spread is measured mostly in *yards*, so a high 'spread "
        "kept' mainly means the yards are rebuilt well. Compare the touchdown and "
        "games columns above.",
    )

takeaway(
    "PCA turns many correlated features into a few new axes, sorted by how much of "
    "the spread they capture. Always standardise first when features have different "
    "units, or PCA will simply pick the features with the biggest numbers.",
)
