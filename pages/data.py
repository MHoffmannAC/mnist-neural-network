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
from pages.utils.nfl_schedule import (
    DRAFT_DATES,
    SB_DATES,
    SB_ROMANS,
    get_nfl_season_year,
    get_phase_labels,
)
from pages.utils.ts import TRENDS_PATH, load_nfl_trends
from pages.utils.ui import apply_base_css, metric_card

st.set_page_config(layout="wide", page_title="Sports Dataset Explorer")
apply_base_css("amber")

DATASETS = {
    "🏈 Google Search Interest: NFL": {
        "type": "timeseries",
        "path": TRENDS_PATH,
        "description": """
            <h3>🏈 Google Search Interest: NFL (2009 - Present)</h3>
            <p><strong>Source:</strong> Daily Google Search interest for the query "NFL", normalized on a 0 to 100 scale.</p>
            <p><strong>Context & Insights:</strong></p>
            <ul>
                <li><strong>Regular Season (September - December):</strong> Features structured surges matching active play weeks.</li>
                <li><strong>Postseason & Super Bowl (January - February):</strong> Displays the absolute historical search volume peaks.</li>
                <li><strong>NFL Draft (Late April):</strong> Captures a reliable off-season highlight spike.</li>
                <li><strong>Off-Season (May - July):</strong> Represents the yearly baseline minimum search levels.</li>
            </ul>
        """,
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
        (load_mnist(), DIGIT_CLASSES) if loader == "mnist" else (load_fashion_mnist(), FASHION_CLASSES)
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
                col.image(img if img.ndim == 3 and img.shape[2] == 3 else as_display(img), width="stretch")
    with tab_balance:
        counts = pd.DataFrame(
            {"Class": classes, "Images": np.bincount(train_labels, minlength=len(classes))},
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
        means = [images[labels == c].astype("float32").mean(axis=0) for c in range(len(classes))]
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
            tooltip=["True Role", alt.Tooltip("Rush:Q", format=".0f"), alt.Tooltip("Rec:Q", format=".0f")],
        )
        .properties(height=420)
        .interactive(),
        width="stretch",
    )
    summary = (
        df.groupby("True Role")[["Rush", "Rec"]]
        .agg(["count", "mean", "std"])
        .round(0)
    )
    summary.columns = [f"{feat} {stat}" for feat, stat in summary.columns]
    summary = summary.drop(columns="Rec count").rename(columns={"Rush count": "Players"})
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


@st.cache_data(max_entries=1)
def load_dataset(filepath):
    # Reuse the cached trends data shared with the time-series pages
    df = load_nfl_trends() if filepath == TRENDS_PATH else pd.read_csv(filepath)
    df["ds"] = pd.to_datetime(df["ds"])

    df["Phase"] = get_phase_labels(df["ds"])
    df["Season_Year"] = get_nfl_season_year(df["ds"])

    df["Segment_ID"] = (df["Phase"] != df["Phase"].shift()).cumsum()
    return df


st.title("📊 Sports Dataset Explorer")

dataset_choice = st.selectbox(
    "Choose a Dataset to Explore:",
    ["Select a dataset..."] + list(DATASETS.keys()),
    index = 1,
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

    if info["type"] == "image":
        show_image_dataset(info["loader"])
    elif info["type"] == "tabular":
        show_player_dataset()
    if info["type"] != "timeseries":
        with st.expander("📖 Source Metadata"):
            st.markdown(info["description"], unsafe_allow_html=True)
        st.stop()

    df_raw = load_dataset(info["path"])

    st.subheader("🔍 Interactive Data Filters")

    min_selectable_date = df_raw["ds"].min().to_pydatetime()
    max_selectable_date = df_raw["ds"].max().to_pydatetime()

    date_range = st.date_input(
        "Define Display Range:",
        value=(min_selectable_date, max_selectable_date),
        min_value=min_selectable_date,
        max_value=max_selectable_date,
        help="Adjust the start and end dates to focus on a specific era.",
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_selectable_date, max_selectable_date

    df_filtered = df_raw[
        (df_raw["ds"] >= pd.to_datetime(start_date))
        & (df_raw["ds"] <= pd.to_datetime(end_date))
    ].copy()

    col1, col2, col3, col4 = st.columns(4)

    if not df_filtered.empty:
        with col1:
            metric_card("Filtered Days", f"{len(df_filtered)}")
        with col2:
            metric_card("Average Search Score", f"{df_filtered['y'].mean():.2f}")
        with col3:
            max_idx = df_filtered["y"].idxmax()
            peak_score = df_filtered.loc[max_idx, "y"]
            metric_card("Peak Search Score", f"{peak_score:.1f}")
        with col4:
            peak_date = df_filtered.loc[max_idx, "ds"].strftime("%b %d, %Y")
            metric_card(
                "Peak Score Date",
                peak_date,
                value_style="font-size: 1.45rem; padding-top: 0.3rem;",
            )
    else:
        st.warning("Please select a valid date range to view statistical metrics.")

    st.markdown("<br>", unsafe_allow_html=True)

    tab_chart, tab_table, tab_metadata = st.tabs(
        [
            "📊 Interactive Trend Chart",
            "🗂️ Sliced Data Table & Export",
            "📖 Source Metadata",
        ],
    )

    with tab_chart:
        if not df_filtered.empty:
            col_toggle1, col_toggle2 = st.columns(2)
            with col_toggle1:
                highlight_seasons = st.toggle(
                    "Highlight NFL Calendar Phases",
                    value=False,
                    help="Color-code the Preseason, Regular Season, Postseason, and Off-season stages cleanly without crossover line artifacts.",
                )
            with col_toggle2:
                show_events = st.toggle(
                    "Display Special Events (Draft & Super Bowls)",
                    value=False,
                    help="Overlay vertical colored dotted indicator lines corresponding to Super Bowls and Draft days.",
                )

            st.markdown("<br>", unsafe_allow_html=True)

            if highlight_seasons:
                color_scale = alt.Scale(
                    domain=["Regular Season", "Postseason", "Preseason", "Off-season"],
                    range=["#fbbf24", "#ef4444", "#f59e0b", "#475569"],
                )

                chart_df = df_filtered.copy()
                chart_df["Season_Phase"] = (
                    chart_df["Phase"] + "_" + chart_df["Segment_ID"].astype(str)
                )

                base_line = (
                    alt.Chart(chart_df)
                    .mark_line(color="#334155", strokeWidth=1, opacity=0.3)
                    .encode(
                        x=alt.X("ds:T"),
                        y=alt.Y("y:Q"),
                    )
                )

                phase_lines = (
                    alt.Chart(chart_df)
                    .mark_line(strokeWidth=1.8)
                    .encode(
                        x=alt.X("ds:T", title="Date"),
                        y=alt.Y("y:Q", title="Search Interest Score (0 - 100)"),
                        color=alt.Color(
                            "Phase:N",
                            scale=color_scale,
                            legend=alt.Legend(title="NFL Calendar Phase"),
                        ),
                        detail="Season_Phase:N",
                        tooltip=[
                            alt.Tooltip("ds:T", title="Date", format="%B %d, %Y"),
                            alt.Tooltip("y:Q", title="Search Interest"),
                            alt.Tooltip("Phase:N", title="NFL Phase"),
                        ],
                    )
                )
                chart_layers = [base_line, phase_lines]

            else:
                chart_df = df_filtered.copy()
                chart_df["Series"] = "Search Interest"

                trend_line = (
                    alt.Chart(chart_df)
                    .mark_line(strokeWidth=1.8)
                    .encode(
                        x=alt.X("ds:T", title="Date"),
                        y=alt.Y("y:Q", title="Search Interest Score (0 - 100)"),
                        color=alt.Color(
                            "Series:N",
                            scale=alt.Scale(
                                domain=["Search Interest"],
                                range=["#fbbf24"],
                            ),
                            legend=alt.Legend(title="NFL Calendar Phase"),
                        ),
                        tooltip=[
                            alt.Tooltip("ds:T", title="Date", format="%B %d, %Y"),
                            alt.Tooltip("y:Q", title="Search Interest"),
                        ],
                    )
                )
                chart_layers = [trend_line]

            if show_events:
                visible_drafts = [
                    pd.Timestamp(d)
                    for d in DRAFT_DATES
                    if pd.Timestamp(start_date)
                    <= pd.Timestamp(d)
                    <= pd.Timestamp(end_date)
                ]
                visible_sbs = [
                    pd.Timestamp(s)
                    for s in SB_DATES
                    if pd.Timestamp(start_date)
                    <= pd.Timestamp(s)
                    <= pd.Timestamp(end_date)
                ]

                event_records = []
                for d in visible_drafts:
                    event_records.append(
                        {
                            "ds": d,
                            "Event": "NFL Draft",
                            "Detail": f"NFL Draft {d.year}",
                        },
                    )
                for s in visible_sbs:
                    roman = SB_ROMANS.get(s.year, "")
                    label = f"Super Bowl {roman}" if roman else "Super Bowl"
                    event_records.append(
                        {
                            "ds": s,
                            "Event": "Super Bowl",
                            "Detail": f"{label} ({s.year})",
                        },
                    )

                events_df = pd.DataFrame(event_records)

                if not events_df.empty:
                    event_rules = (
                        alt.Chart(events_df)
                        .mark_rule(strokeWidth=1.5, strokeDash=[4, 4])
                        .encode(
                            x="ds:T",
                            color=alt.Color(
                                "Event:N",
                                scale=alt.Scale(
                                    domain=["NFL Draft", "Super Bowl"],
                                    range=["#10b981", "#ef4444"],
                                ),
                                legend=alt.Legend(title="Special Events"),
                            ),
                            tooltip=[
                                alt.Tooltip(
                                    "ds:T",
                                    title="Event Date",
                                    format="%B %d, %Y",
                                ),
                                alt.Tooltip("Detail:N", title="Event Description"),
                            ],
                        )
                    )
                    chart_layers.append(event_rules)

            chart = (
                alt.layer(*chart_layers)
                .resolve_scale(
                    color="independent",
                )
                .properties(
                    width="container",
                    height=450,
                    background="transparent",
                )
                .interactive()
            )

            st.altair_chart(chart, width="stretch")

    with tab_table:
        if not df_filtered.empty:
            col_table, col_download = st.columns([2, 1])

            clean_display_df = df_filtered[["ds", "y", "Phase"]].rename(
                columns={"ds": "Date", "y": "Search Score"},
            )

            with col_table:
                st.write("### Sliced Data Table View")
                st.dataframe(clean_display_df, width="stretch", hide_index=True)

            with col_download:
                st.write("### Export Selection")
                st.write(
                    "Generate a CSV of the filtered slice for external sports analytics pipelines.",
                )
                csv_data = clean_display_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Filtered Selection as CSV",
                    data=csv_data,
                    file_name=f"sliced_trends_{start_date}_to_{end_date}.csv",
                    mime="text/csv",
                    width="stretch",
                )

    with tab_metadata:
        st.markdown(
            f"""
            <div class="info-card">
                {DATASETS[dataset_choice]["description"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

        clean_raw_df = df_raw[["ds", "y", "Phase"]].rename(
            columns={"ds": "Date", "y": "Search Score"},
        )

        st.write("### Complete Raw Dataset Preview")
        st.dataframe(clean_raw_df, width="stretch", hide_index=True)
