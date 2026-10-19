"""NFL Google Trends explorer, shared by the main and the Prophet app's data pages."""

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
from pages.utils.ts import load_nfl_trends, resample_trends
from pages.utils.ui import metric_card, term

TRENDS_DESCRIPTION = """
            <h3>🏈 Google Search Interest: NFL (2009 - Present)</h3>
            <p><strong>Source:</strong> Daily Google Search interest for the query "NFL", normalized on a 0 to 100 scale.</p>
            <p><strong>Context & Insights:</strong></p>
            <ul>
                <li><strong>Regular Season (September - December):</strong> Features structured surges matching active play weeks.</li>
                <li><strong>Postseason & Super Bowl (January - February):</strong> Displays the absolute historical search volume peaks.</li>
                <li><strong>NFL Draft (Late April):</strong> Captures a reliable off-season highlight spike.</li>
                <li><strong>Off-Season (May - July):</strong> Represents the yearly baseline minimum search levels.</li>
            </ul>
        """
MAY = 5  # the NFL year runs from the draft (late April) to the next draft


def with_phases(df: pd.DataFrame) -> pd.DataFrame:
    """Add NFL calendar phase, league year and phase-segment id columns."""
    df = df.copy()
    df["Phase"] = get_phase_labels(df["ds"])
    df["Season_Year"] = get_nfl_season_year(df["ds"])
    df["Segment_ID"] = (df["Phase"] != df["Phase"].shift()).cumsum()
    return df


@st.cache_data(max_entries=1)
def load_trends_with_phases() -> pd.DataFrame:
    # Reuse the cached trends data shared with the time-series pages
    df = load_nfl_trends().copy()
    df["ds"] = pd.to_datetime(df["ds"])
    return with_phases(df)


def year_over_year_view(df_raw: pd.DataFrame) -> None:
    """One line per NFL year (May to April), so seasons can be compared directly."""
    st.write(
        "Each line is one NFL year, from May (after the draft) to the next April. "
        "Stacking the years on top of each other shows the **seasonal pattern** "
        "(the same shape every year) and the **trend** (lines moving up or down).",
    )
    c1, c2 = st.columns([1, 2])
    resolution = c1.radio(
        "Resolution",
        ["Weekly", "Monthly"],
        horizontal=True,
        key="yoy_res",
        help=term("resolution"),
    )
    df = resample_trends(df_raw[["ds", "y"]], resolution)
    season = df["ds"].dt.year - (df["ds"].dt.month < MAY)
    df["Season"] = [f"{y}/{str(y + 1)[-2:]}" for y in season]
    # Map every date onto one reference year (2000/01) to align the seasons
    df["Aligned"] = pd.to_datetime(
        {
            "year": 2000 + (df["ds"].dt.month < MAY),
            "month": df["ds"].dt.month,
            "day": df["ds"].dt.day.clip(upper=28),
        },
    )
    seasons = list(dict.fromkeys(df["Season"]))
    highlight = c2.multiselect(
        "Highlight seasons",
        seasons,
        default=seasons[-2:],
        key="yoy_highlight",
    )
    df["Highlighted"] = df["Season"].isin(highlight)
    avg = df.groupby("Aligned", as_index=False)["y"].mean()

    x = alt.X("Aligned:T", title=None, axis=alt.Axis(format="%b", tickCount=12))
    y = alt.Y("y:Q", title="Search Interest Score (0 - 100)")
    others = (
        alt.Chart(df[~df["Highlighted"]])
        .mark_line(color="#475569", strokeWidth=1, opacity=0.5)
        .encode(
            x=x,
            y=y,
            detail="Season:N",
            tooltip=["Season", alt.Tooltip("y:Q", format=".1f")],
        )
    )
    chosen = (
        alt.Chart(df[df["Highlighted"]])
        .mark_line(strokeWidth=2.5)
        .encode(
            x=x,
            y=y,
            color=alt.Color("Season:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["Season", alt.Tooltip("y:Q", format=".1f")],
        )
    )
    mean_line = (
        alt.Chart(avg)
        .mark_line(color="#fbbf24", strokeDash=[6, 4], strokeWidth=2)
        .encode(x=x, y=y)
    )
    st.altair_chart(
        (others + mean_line + chosen).properties(height=420),
        width="stretch",
    )
    st.caption(
        "Grey: all other seasons. Dashed amber: the average season. Every year shows "
        "the same shape: quiet summer, rising through the regular season, the "
        "Super Bowl peak in February and the small draft bump in late April.",
    )

    yearly = df.groupby("Season", as_index=False)["y"].mean()
    st.altair_chart(
        alt.Chart(yearly)
        .mark_bar(color="#fbbf24")
        .encode(
            x=alt.X("Season:N", sort=seasons, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("y:Q", title="Average interest"),
            tooltip=["Season", alt.Tooltip("y:Q", format=".1f")],
        )
        .properties(height=220, title="Average interest per NFL year (the trend)"),
        width="stretch",
    )
    st.caption(
        "The first and last bars cover only part of a year, so compare the full "
        "seasons in between.",
    )


def show_trends_explorer(description: str = TRENDS_DESCRIPTION) -> None:
    """Date filter, KPIs, trend chart, year-over-year view, table/export and metadata."""
    df_raw = load_trends_with_phases()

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

    tab_chart, tab_yoy, tab_table, tab_metadata = st.tabs(
        [
            "📊 Interactive Trend Chart",
            "📅 Year over Year",
            "🗂️ Sliced Data Table & Export",
            "📖 Source Metadata",
        ],
    )

    with tab_chart:
        if not df_filtered.empty:
            resolution = st.radio(
                "Resolution",
                ["Daily", "Weekly", "Monthly"],
                horizontal=True,
                help=term("resolution"),
            )
            chart_src = (
                df_filtered
                if resolution == "Daily"
                else with_phases(
                    resample_trends(df_filtered[["ds", "y"]], resolution),
                )
            )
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

                chart_df = chart_src.copy()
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
                chart_df = chart_src.copy()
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

    with tab_yoy:
        year_over_year_view(df_raw)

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
                {description}
            </div>
            """,
            unsafe_allow_html=True,
        )

        clean_raw_df = df_raw[["ds", "y", "Phase"]].rename(
            columns={"ds": "Date", "y": "Search Score"},
        )

        st.write("### Complete Raw Dataset Preview")
        st.dataframe(clean_raw_df, width="stretch", hide_index=True)
