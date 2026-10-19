import streamlit as st

from pages.utils.trends_explorer import show_trends_explorer
from pages.utils.ui import apply_base_css

# The standalone Prophet app only has the NFL trends data set, so there's no
# data set selector here. The explorer itself is shared with pages/data.py.
st.set_page_config(layout="wide", page_title="Prophet Dataset Explorer")
apply_base_css("amber")

st.title("📊 NFL Search Interest Explorer")
st.caption("Used on:")
st.page_link("pages/ts_prophet.py", label="Prophet")

show_trends_explorer()
