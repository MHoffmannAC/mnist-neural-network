"""Shared look & feel and beginner-guidance components for all pages."""

from collections.abc import Mapping
from typing import Any

import streamlit as st

from pages.utils.catalog import next_steps
from pages.utils.glossary import GLOSSARY

ADVANCED_MODE_KEY = "_advanced_mode"

# Page-specific accent colors: (border, value text)
ACCENTS = {
    "green": ("#10b981", "#34d399"),
    "blue": ("#3b82f6", "#60a5fa"),
    "amber": ("#f59e0b", "#fbbf24"),
    "purple": ("#8b5cf6", "#a78bfa"),
}


def apply_base_css(accent: str = "green") -> None:
    """Inject the shared playground styling (headings, metric cards, buttons)."""
    border, value = ACCENTS[accent]
    st.markdown(
        f"""
<style>
    h1, h2, h3, h4 {{
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }}
    .metric-card {{
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 0.5rem;
        padding: 1.2rem;
        text-align: center;
        border-bottom: 4px solid {border};
    }}
    .metric-value {{
        font-size: 1.8rem;
        font-weight: bold;
        color: {value};
    }}
    .metric-label {{
        font-size: 0.85rem;
        color: #94a3b8;
    }}
    .info-card, .explanation-box {{
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 0.75rem;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }}
    .stButton>button {{
        width: 100%;
        border-radius: 20px;
    }}
</style>
""",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, value_style: str = "") -> None:
    """Render a styled KPI card (place it inside a column)."""
    style = f' style="{value_style}"' if value_style else ""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value"{style}>{value}</div></div>',
        unsafe_allow_html=True,
    )


def page_intro(what: str, try_this: list[str]) -> None:
    """Beginner box at the top of a page: what the model is and what to try."""
    with st.expander("👋 Start here", expanded=True):
        st.markdown(f"**What is this?** {what}")
        if try_this:
            st.markdown(
                "**Try this:**\n"
                + "\n".join(f"{i}. {t}" for i, t in enumerate(try_this, 1)),
            )


def takeaway(text: str) -> None:
    """Closing 'what did I just learn' box at the bottom of a page, followed by the
    'Where next?' links to the neighbouring and related pages."""
    st.success(f"🎓 **Key takeaway:** {text}")
    next_steps()


def advanced_mode() -> bool:
    """Sidebar toggle shared by all pages; True shows expert-level controls."""
    enabled = st.sidebar.toggle(
        "🔧 Advanced mode",
        value=st.session_state.get(ADVANCED_MODE_KEY, False),
        help="Show all model settings. Leave off for a guided experience "
        "with sensible defaults.",
    )
    st.session_state[ADVANCED_MODE_KEY] = enabled
    return enabled


def set_state(values: Mapping[str, Any]) -> None:
    """Button callback: set several session-state keys (keyed widgets included)."""
    for key, val in values.items():
        st.session_state[key] = val


def toggle(key: str) -> None:
    """Button callback: flip a boolean in session state, e.g. Train/Pause.

    Use callbacks (`on_click=`) instead of `if st.button(): ...; st.rerun()`: an
    early rerun drops the values of widgets that haven't been drawn yet in that run.
    """
    st.session_state[key] = not st.session_state.get(key, False)


def preset_buttons(presets: Mapping[str, Mapping[str, Any]]) -> None:
    """One-click experiments: each button sets keyed widgets to the given values."""
    cols = st.columns(len(presets))
    for col, (label, values) in zip(cols, presets.items(), strict=True):
        col.button(label, on_click=set_state, args=(values,))


def term(name: str) -> str:
    """Plain-language glossary explanation, for use as a widget `help=` text."""
    return GLOSSARY[name]
