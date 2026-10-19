import sys

if sys.platform == "darwin":
    # On macOS, TensorFlow training deadlocks if pyarrow (loaded by pandas,
    # scikit-learn and statsmodels) was imported first. Importing TensorFlow up
    # front avoids that. Linux (Streamlit Cloud) skips this so it doesn't pay
    # TensorFlow's memory until a deep-learning page is opened.
    import tensorflow  # noqa: F401

import streamlit as st

from pages.utils.catalog import SECTIONS
from pages.utils.state import enter_page


def main() -> None:
    st.set_page_config(layout="wide")
    st.set_option("client.showErrorDetails", value=False)

    # Sidebar groups and order come from the catalog, like the homepage paths
    nav = {
        "General Pages": [
            st.Page(
                "pages/start.py",
                title="Homepage",
                icon=":material/house:",
                default=True,
            ),
            st.Page(
                "pages/data.py",
                title="Data Sets",
                icon=":material/description:",
            ),
        ],
    }
    for section in SECTIONS:
        nav[section.nav_title] = [
            st.Page(p.file, title=p.title, icon=p.icon) for p in section.pages
        ]
    page = st.navigation(nav, expanded=True)

    enter_page(page.title)
    page.run()


if __name__ == "__main__":
    main()
