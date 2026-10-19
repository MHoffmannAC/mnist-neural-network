import altair as alt
import pandas as pd
import streamlit as st

from pages.utils.nfl_schedule import (
    DRAFT_DATES,
    SB_DATES,
    SB_ROMANS,
    get_nfl_season_year,
    get_phase_labels,
)
from pages.utils.ts import TRENDS_PATH, load_nfl_trends
from pages.utils.ui import apply_base_css, metric_card

st.set_page_config(layout="wide", page_title="Prophet Dataset Explorer")
apply_base_css("amber")

DATASETS = {
    "🏈 Google Search Interest: NFL": {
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
        "used_on": [("pages/ts_prophet.py", "Prophet")],
    },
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
    df_raw = load_dataset(DATASETS[dataset_choice]["path"])

    used_on = DATASETS[dataset_choice]["used_on"]
    st.caption("Used on these pages:")
    for col, (page_file, title) in zip(
        st.columns(len(used_on)),
        used_on,
        strict=True,
    ):
        col.page_link(page_file, label=title)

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
