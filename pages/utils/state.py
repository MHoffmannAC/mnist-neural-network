"""Session-state housekeeping to keep memory low on Streamlit Cloud."""

import gc

import streamlit as st

from pages.utils.ui import ADVANCED_MODE_KEY

ACTIVE_PAGE_KEY = "_active_page"

# Keys that intentionally survive a page switch
GLOBAL_KEYS = {ACTIVE_PAGE_KEY, ADVANCED_MODE_KEY}


def enter_page(page_id: str) -> None:
    """Drop everything the previous page stored in session state.

    Pages keep models, training histories and datasets in session state. Without
    this, a student who visited the neural-network page would carry its Keras model
    around for the rest of the session, and pages sharing generic keys (e.g.
    `history`) would read each other's objects.
    """
    if st.session_state.get(ACTIVE_PAGE_KEY) == page_id:
        return

    for key in list(st.session_state.keys()):
        if key not in GLOBAL_KEYS:
            del st.session_state[key]
    st.session_state[ACTIVE_PAGE_KEY] = page_id
    gc.collect()
