import streamlit as st

from pages.utils.catalog import DATA_PAGE, LEVEL_BADGES, SECTIONS
from pages.utils.ui import apply_base_css

apply_base_css("green")

st.header("Welcome to the Machine Learning Playground")
st.write(
    "Learn machine learning by playing with it. Every page lets you change a model's "
    "settings and immediately see what happens, using NFL-themed data.",
)

st.subheader("How to use a page")
c1, c2, c3 = st.columns(3)
c1.info(
    "**1. Read the 👋 Start here box** at the top: what the model does and what "
    "to try.",
)
c2.info(
    "**2. Play with the sidebar.** Hover over the ❔ icons for plain-language "
    "explanations.",
)
c3.info(
    "**3. Check the 🎓 Key takeaway** at the bottom, then follow **🧭 Where "
    "next?** to the next page.",
)

st.subheader("Learning paths")
st.page_link(
    DATA_PAGE,
    label="**Start here: Data Sets.** Get to know the data before modelling it.",
    icon=":material/description:",
)
st.caption(
    "The paths are in the recommended order, and within each path you work from "
    "top to bottom. New to machine learning? Start with Linear Regression.",
)

for section in SECTIONS:
    with st.expander(section.heading, expanded=True):
        for p in section.pages:
            link_col, level_col = st.columns([5, 1])
            with link_col:
                st.page_link(p.file, label=f"**{p.title}**: {p.description}")
            level_col.caption(LEVEL_BADGES[p.level])

st.warning("""If you enjoy the mix of NFL and Data Science, consider checking out my other pages:\n
- [NFL Gameday Analyzer](https://nfl-gameday.streamlit.app/): a bunch of Data Science approaches based on NFL data, including models to predict game outcomes or the next play type and you can even let an AI guess which logo you are drawing. It's a fun way to see Data Science in action with NFL data!\n
- [NFL DataScience Challenges](https://nfl-ds-challenges.streamlit.app/): a collection of Data Science challenges based on NFL data, including datasets and problems to solve. It's a great way to practice your Data Science skills with real-world NFL data!
         """)
