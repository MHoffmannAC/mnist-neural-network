import streamlit as st

from pages.utils.state import enter_page


def main() -> None:
    st.set_page_config(layout="wide")
    st.set_option("client.showErrorDetails", value=False)

    with st.sidebar:
        st.page_link(
            "https://nfl-gameday.streamlit.app/",
            label="NFL Gameday Analyzer",
            icon=":material/sports_football:",
        )
        st.page_link(
            "https://nfl-ds-challenges.streamlit.app/",
            label="NFL DataScience Challenges",
            icon=":material/sports_football:",
        )
        st.page_link(
            "https://machine-learning-playgrounds.streamlit.app/",
            label="Other ML Playgrounds",
            icon=":material/person_play:",
        )

    page = st.navigation(
        [
            st.Page(
                "pages/start_prophet.py",
                title="Homepage",
                icon=":material/house:",
                default=True,
            ),
            st.Page(
                "pages/data_prophet.py",
                title="Data",
                icon=":material/description:",
            ),
            st.Page(
                "pages/ts_prophet.py",
                title="Prophet",
                icon=":material/auto_awesome:",
            ),
        ],
        expanded=True,
    )

    enter_page(page.title)
    page.run()


if __name__ == "__main__":
    main()
