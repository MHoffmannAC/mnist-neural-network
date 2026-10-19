import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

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

st.set_page_config(layout="wide", page_title="GMM NFL Playground")
apply_base_css("purple")

COV_HELP = {
    "full": "Each cloud can be any ellipse, stretched and tilted in any direction.",
    "tied": "All clouds share the same ellipse shape and tilt.",
    "diag": "Ellipses may be stretched, but only along the axes (no tilt).",
    "spherical": "Every cloud is a circle (like K-Means, but soft).",
}


def full_covariances(gmm, n_features=2):
    """One 2x2 covariance matrix per component, whatever the covariance type."""
    cov, k = gmm.covariances_, gmm.n_components
    if gmm.covariance_type == "full":
        return cov
    if gmm.covariance_type == "tied":
        return np.repeat(cov[None], k, axis=0)
    if gmm.covariance_type == "diag":
        return np.array([np.diag(c) for c in cov])
    return np.array([np.eye(n_features) * c for c in cov])


def ellipse_points(gmm, scaler, n_std=2.0, n_points=60):
    """Outline of each Gaussian (2 standard deviations), back in raw yards."""
    rows = []
    angles = np.linspace(0, 2 * np.pi, n_points)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    scale = np.diag(scaler.scale_)
    for i, (mean, cov) in enumerate(
        zip(gmm.means_, full_covariances(gmm), strict=True),
    ):
        cov_raw = scale @ cov @ scale
        mean_raw = mean * scaler.scale_ + scaler.mean_
        vals, vecs = np.linalg.eigh(cov_raw)
        outline = (vecs @ np.diag(n_std * np.sqrt(np.maximum(vals, 0))) @ circle).T
        outline += mean_raw
        rows.extend(
            {"Rush": x, "Rec": y, "Gaussian_Label": f"Gaussian {i}", "order": j}
            for j, (x, y) in enumerate(outline)
        )
    return pd.DataFrame(rows)


# --- Sidebar ---
st.session_state.setdefault("gmm_k", 4)
st.session_state.setdefault("gmm_cov", "full")

with st.sidebar:
    st.title("🟣 GMM Hyperparameters")
    advanced = advanced_mode()
    selected_roles = select_roles()

    st.markdown("---")
    st.subheader("2. GMM Configuration")
    n_components = st.slider(
        "Number of Gaussians (K)",
        2,
        8,
        key="gmm_k",
        help="How many overlapping 'clouds' the model may use. The section *How "
        "many clusters?* below helps choose.",
    )
    covariance_type = st.selectbox(
        "Covariance Type (cloud shape)",
        list(COV_HELP),
        key="gmm_cov",
        help=" ".join(f"**{k}**: {v}" for k, v in COV_HELP.items()),
    )
    seed, n_init = 42, 1
    if advanced:
        seed = st.number_input(
            "Random seed",
            0,
            999,
            42,
            help="GMM starts from random positions; another seed can give another result.",
        )
        n_init = st.slider(
            "Restarts (n_init)",
            1,
            10,
            1,
            help="Fit the model several times from different starts and keep the best.",
        )

# --- Main Layout ---
st.title("🧠 Gaussian Mixture Model (GMM) Playground")
page_intro(
    "A GMM assumes the players come from **K overlapping clouds** (Gaussian "
    "distributions), each with its own centre and ellipse shape. Unlike K-Means, the "
    "assignment is **soft**: a hybrid player can belong 70% to one cloud and 30% to "
    "another.",
    [
        "Compare **K too small**, **just right** and **too big** below. Watch the "
        "ellipses and the match with the real roles.",
        "Switch the **cloud shape** between *spherical* and *full*: circles vs. "
        "tilted ellipses.",
        "Add **RB (Hybrid)** and look at the *Identity Crisis* table: which players "
        "is the model unsure about?",
    ],
)
st.markdown("**Try this** (with the default 4 roles):")
preset_buttons(
    {
        "K too small (2)": {"gmm_k": 2, "gmm_cov": "full"},
        "K just right (4)": {"gmm_k": 4, "gmm_cov": "full"},
        "K too big (7)": {"gmm_k": 7, "gmm_cov": "full"},
        "Circles only (K=4, spherical)": {"gmm_k": 4, "gmm_cov": "spherical"},
    },
)

if not selected_roles:
    st.warning("Please select at least one player group in the sidebar.")
    st.stop()

df = generate_ml_data(selected_roles).copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[FEATURES])

gmm = GaussianMixture(
    n_components=n_components,
    covariance_type=covariance_type,
    random_state=seed,
    n_init=n_init,
    max_iter=100,
).fit(X_scaled)
df["Cluster"] = gmm.predict(X_scaled)
probs = gmm.predict_proba(X_scaled)
df["Confidence"] = probs.max(axis=1)
df["Prob_String"] = [
    ", ".join(f"G{i}: {p:.0%}" for i, p in enumerate(row) if p >= 0.01)  # noqa: PLR2004
    for row in probs
]
df["Gaussian_Label"] = df["Cluster"].apply(lambda x: f"Gaussian {x}")

m1, m2, m3 = st.columns(3)
with m1:
    metric_card("BIC", f"{gmm.bic(X_scaled):,.0f}")
with m2:
    metric_card("Avg Confidence", f"{df['Confidence'].mean():.1%}")
with m3:
    metric_card("Total Players", f"{len(df)}")
st.caption(f"BIC: {term('bic')}")

col_plot, col_analysis = st.columns([2.5, 1])
with col_plot:
    labels = [f"Gaussian {i}" for i in range(n_components)]
    color_scale = alt.Scale(domain=labels, scheme="tableau10")
    scatter = (
        alt.Chart(df)
        .mark_circle(stroke="white", strokeWidth=0.5)
        .encode(
            x=alt.X("Rush:Q", title="Rushing Yards"),
            y=alt.Y("Rec:Q", title="Receiving Yards"),
            color=alt.Color(
                "Gaussian_Label:N",
                scale=color_scale,
                title="Most Likely Gaussian",
            ),
            size=alt.Size(
                "Confidence:Q",
                scale=alt.Scale(range=[40, 300]),
                title="Confidence",
            ),
            opacity=alt.condition(
                alt.datum.Confidence < 0.6,  # noqa: PLR2004
                alt.value(0.5),
                alt.value(0.9),
            ),
            tooltip=["True Role", "Rush", "Rec", "Gaussian_Label", "Prob_String"],
        )
    )
    ellipses = (
        alt.Chart(ellipse_points(gmm, scaler))
        .mark_line(strokeWidth=2, strokeDash=[6, 3])
        .encode(
            x="Rush:Q",
            y="Rec:Q",
            color=alt.Color("Gaussian_Label:N", scale=color_scale),
            detail="Gaussian_Label:N",
            order="order:Q",
        )
    )
    st.altair_chart(
        (ellipses + scatter).properties(height=560).interactive(),
        width="stretch",
    )
    st.caption(
        f"Dashed lines: each cloud's shape (2 standard deviations). "
        f"**{covariance_type}**: {COV_HELP[covariance_type]} Small, faded dots are "
        "players the model is unsure about.",
    )

with col_analysis:
    st.subheader("Probabilistic Analysis")
    st.write(
        "GMM is great for **hybrid roles**: players between two clouds get split "
        "probabilities instead of a hard label.",
    )
    low_conf = df.sort_values("Confidence").head(5)[
        ["True Role", "Confidence", "Prob_String"]
    ]
    st.markdown("**Top 5 'Identity Crisis' Players:**")
    st.dataframe(
        low_conf.style.format({"Confidence": "{:.0%}"}),
        width="stretch",
        hide_index=True,
    )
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
st.header("🎯 Gaussians vs. real roles")
cluster_match_section(
    df["True Role"],
    df["Gaussian_Label"],
    "the mixture",
    "Uses each player's most likely Gaussian.",
)

# --- How many clusters? ---
st.header("🔢 How many clusters?")
st.write(
    "Without labels, we fit a GMM for every K from 2 to 8 (with *full* cloud shapes) "
    "and compare scores. The **BIC** rewards a good fit but punishes extra clouds, so "
    "its minimum is a good guess for K.",
)
k_selection_section(X_scaled, n_components, "gmm")

takeaway(
    "A GMM is a 'soft' K-Means with flexible ellipse shapes: it tells you how sure it "
    "is about each player, which is exactly what you want for hybrid roles. You still "
    "choose K, and the BIC helps you do it without labels.",
)
