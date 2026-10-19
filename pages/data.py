import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pages.utils.dl import (
    DIGIT_CLASSES,
    FASHION_CLASSES,
    as_display,
    load_fashion_mnist,
    load_flowers,
    load_mnist,
)
from pages.utils.ml import ROLES, generate_ml_data
from pages.utils.trends_explorer import TRENDS_DESCRIPTION, show_trends_explorer
from pages.utils.ui import apply_base_css, metric_card

st.set_page_config(layout="wide", page_title="Sports Dataset Explorer")
apply_base_css("amber")

DATASETS = {
    "🏈 Google Search Interest: NFL": {
        "type": "timeseries",
        "description": TRENDS_DESCRIPTION,
        "used_on": [
            ("pages/ts-baseline.py", "Baselines"),
            ("pages/ts-ets.py", "Exponential Smoothing"),
            ("pages/ts-sarima.py", "AR, ARIMA, SARIMA"),
            ("pages/ts_prophet.py", "Prophet"),
            ("pages/ts-ml.py", "ML Regression"),
            ("pages/ts-lstm.py", "LSTM"),
            ("pages/ts-validation.py", "Cross Validation"),
            ("pages/ts-leaderboard.py", "Leaderboard"),
        ],
    },
    "🧍 Synthetic NFL Player Stats": {
        "type": "tabular",
        "description": """
            <h3>🧍 Synthetic NFL Player Stats</h3>
            <p><strong>Source:</strong> <em>Simulated</em> season totals (rushing and receiving yards) for seven player
            roles, drawn from a normal distribution per role with a fixed random seed. The numbers are realistic in
            size but belong to no real player.</p>
            <p><strong>Extra stats</strong> (PCA, Linear Regression, Random Forest): carries, targets, rushing and
            receiving touchdowns derived from the yards with noise, plus games played, which is pure noise on purpose.</p>
            <p><strong>Why simulated?</strong> We know the true role of every player, so we can check whether a
            clustering or classification model finds the right groups.</p>
        """,
        "used_on": [
            ("pages/uml-kmeans.py", "KMeans"),
            ("pages/uml-dbscan.py", "DBSCAN"),
            ("pages/uml-gmm.py", "GMM"),
            ("pages/uml-hierarchical.py", "Hierarchical"),
            ("pages/uml-pca.py", "PCA"),
            ("pages/sml-linreg.py", "Linear Regression"),
            ("pages/sml-knn.py", "KNN"),
            ("pages/sml-tree.py", "Decision Tree"),
            ("pages/sml-log_reg.py", "Logistic Regression"),
            ("pages/sml-svm.py", "SVM"),
            ("pages/sml-forest.py", "Random Forest"),
            ("pages/dl-perceptron.py", "Gradient Descent"),
        ],
    },
    "✍️ MNIST: Handwritten Digits": {
        "type": "image",
        "loader": "mnist",
        "description": """
            <h3>✍️ MNIST: Handwritten Digits</h3>
            <p><strong>Source:</strong> 70,000 handwritten digits (0-9) collected from US Census Bureau employees and
            high-school students (Yann LeCun et al.). Each image is 28×28 grey pixels, centred in a 20×20 box.</p>
            <p><strong>Split used here:</strong> 60,000 training images, 5,000 validation images and 5,000 images
            for live testing.</p>
        """,
        "used_on": [
            ("pages/dl-nn_mnist.py", "Neural Network"),
            ("pages/dl-cnn.py", "CNN"),
            ("pages/dl-fashion.py", "Overfitting"),
        ],
    },
    "👕 Fashion-MNIST: Clothes": {
        "type": "image",
        "loader": "fashion",
        "description": """
            <h3>👕 Fashion-MNIST: Clothes</h3>
            <p><strong>Source:</strong> Zalando product photos (Xiao, Rasul &amp; Vollgraf, 2017, MIT licence),
            in exactly the MNIST format: 28×28 grey images in 10 classes. Designed as a harder drop-in replacement
            for MNIST.</p>
            <p><strong>Split used here:</strong> a random 10,000 of the 60,000 training images, 5,000 validation
            images.</p>
        """,
        "used_on": [("pages/dl-fashion.py", "Overfitting")],
    },
    "🌼 Flower Photos": {
        "type": "image",
        "loader": "flowers",
        "description": """
            <h3>🌼 Flower Photos (tf_flowers subset)</h3>
            <p><strong>Source:</strong> the TensorFlow <em>flower_photos</em> dataset (Flickr photos, CC BY 2.0;
            attributions in the archive's LICENSE.txt). We use 80 random photos for each of 5 flowers, centre-cropped
            to 96×96 colour pixels.</p>
            <p><strong>Extra:</strong> each photo also comes with 1,280 features precomputed by a frozen
            MobileNetV2 network (pretrained on ImageNet), used for transfer learning.</p>
        """,
        "used_on": [("pages/dl-transfer.py", "Transfer Learning")],
    },
}


def image_dataset(loader):
    """(images for display, labels, class names, training-set labels) for an image dataset."""
    if loader == "flowers":
        d = load_flowers()
        return d["images"], d["labels"], d["classes"], d["labels"]
    data, classes = (
        (load_mnist(), DIGIT_CLASSES)
        if loader == "mnist"
        else (load_fashion_mnist(), FASHION_CLASSES)
    )
    return data.x_val, data.y_val, classes, data.y_train


def show_image_dataset(loader):
    images, labels, classes, train_labels = image_dataset(loader)
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Images (training)", f"{len(train_labels):,}")
    with c2:
        metric_card("Image size", "×".join(map(str, images.shape[1:3])) + " px")
    with c3:
        metric_card("Classes", f"{len(classes)}")
    st.markdown("<br>", unsafe_allow_html=True)

    tab_samples, tab_balance, tab_average = st.tabs(
        ["🖼️ Samples per class", "⚖️ Class balance", "👻 Average image"],
    )
    with tab_samples:
        offset = st.session_state.get("data_offset", 0)
        if st.button("🎲 Show other examples"):
            offset = st.session_state.data_offset = np.random.randint(0, 20)
        for c, name in enumerate(classes):
            cols = st.columns([1.2] + [1] * 10)
            cols[0].markdown(f"**{name}**")
            idx = np.flatnonzero(labels == c)
            for col, i in zip(cols[1:], np.roll(idx, -offset)[:10], strict=False):
                img = images[i]
                col.image(
                    img if img.ndim == 3 and img.shape[2] == 3 else as_display(img),
                    width="stretch",
                )
    with tab_balance:
        counts = pd.DataFrame(
            {
                "Class": classes,
                "Images": np.bincount(train_labels, minlength=len(classes)),
            },
        )
        st.altair_chart(
            alt.Chart(counts)
            .mark_bar(color="#fbbf24")
            .encode(
                x=alt.X("Class:N", sort=classes, axis=alt.Axis(labelAngle=0)),
                y="Images:Q",
                tooltip=["Class", "Images"],
            )
            .properties(height=280),
            width="stretch",
        )
        st.caption(
            "Every class has about the same number of training images, so plain "
            "accuracy is a fair score here. With imbalanced classes, a model could "
            "score high by always guessing the most common class.",
        )
    with tab_average:
        means = [
            images[labels == c].astype("float32").mean(axis=0)
            for c in range(len(classes))
        ]
        if images.ndim == 4 and images.shape[3] == 3:  # noqa: PLR2004
            means = [m / 255.0 for m in means]
        else:
            means = [as_display(m) for m in means]
        st.image(means, width=90, caption=classes, clamp=True)
        st.caption(
            "The pixel-wise average of all images per class. Sharp averages mean the "
            "images are well aligned (easy for simple models); blurry ones mean a lot "
            "of variation in position and shape.",
        )


def show_player_dataset():
    df = generate_ml_data(ROLES)
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Players", f"{len(df)}")
    with c2:
        metric_card("Features", "2 (Rush, Rec)")
    with c3:
        metric_card("Roles", f"{df['True Role'].nunique()}")
    st.warning("⚠️ These players are **simulated**: realistic numbers, not real people.")
    st.altair_chart(
        alt.Chart(df)
        .mark_circle(size=60, opacity=0.8)
        .encode(
            x=alt.X("Rush:Q", title="Rushing yards per season"),
            y=alt.Y("Rec:Q", title="Receiving yards per season"),
            color=alt.Color("True Role:N", legend=alt.Legend(orient="right")),
            tooltip=[
                "True Role",
                alt.Tooltip("Rush:Q", format=".0f"),
                alt.Tooltip("Rec:Q", format=".0f"),
            ],
        )
        .properties(height=420)
        .interactive(),
        width="stretch",
    )
    summary = (
        df.groupby("True Role")[["Rush", "Rec"]].agg(["count", "mean", "std"]).round(0)
    )
    summary.columns = [f"{feat} {stat}" for feat, stat in summary.columns]
    summary = summary.drop(columns="Rec count").rename(
        columns={"Rush count": "Players"}
    )
    st.dataframe(
        summary.join(pd.Series(ROLE_DESCRIPTIONS, name="What they do")),
        width="stretch",
    )


ROLE_DESCRIPTIONS = {
    "Outside WR": "Wide receiver on the outside: catches long passes, almost never runs the ball.",
    "Slot WR": "Receiver lined up inside: many short catches plus the odd jet sweep run.",
    "RB (Pure)": "Running back who mostly carries the ball.",
    "RB (Hybrid)": "Running back who runs *and* catches passes out of the backfield.",
    "Tight End": "Blocks and catches medium passes; rarely runs.",
    "QB (Pocket)": "Quarterback who throws from the pocket; few runs, no catches.",
    "QB (Dual-Threat)": "Quarterback who also runs a lot; no catches.",
}


st.title("📊 Sports Dataset Explorer")

dataset_choice = st.selectbox(
    "Choose a Dataset to Explore:",
    ["Select a dataset..."] + list(DATASETS.keys()),
    index=1,
)

if dataset_choice == "Select a dataset...":
    st.markdown(
        """
        <div class="info-card">
            <h2>👋 Welcome to the Sports Dataset Explorer</h2>
            <p>Please select a dataset from the dropdown above to filter, inspect, and analyze historical records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 📚 Available Datasets & Metadata Descriptions")
    for name, info in DATASETS.items():
        st.markdown(
            f"""
            <div class="info-card">
                {info["description"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    info = DATASETS[dataset_choice]
    st.caption("Used on these pages:")
    for col, (page_file, title) in zip(
        st.columns(len(info["used_on"])),
        info["used_on"],
        strict=True,
    ):
        col.page_link(page_file, label=title)

    if info["type"] == "timeseries":
        show_trends_explorer()
    else:
        if info["type"] == "image":
            show_image_dataset(info["loader"])
        else:
            show_player_dataset()
        with st.expander("📖 Source Metadata"):
            st.markdown(info["description"], unsafe_allow_html=True)
