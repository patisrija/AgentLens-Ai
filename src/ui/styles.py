"""Light & Dark SaaS design system for AgentLens AI (removes empty top bar, Deploy button, and graph toolbars)."""

from __future__ import annotations

import streamlit as st


COMMON_CSS = """
<style>
    /* Remove empty top header bar, Deploy button, and extra toolbar clutter */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
    }
    [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"],
    .stDeployButton,
    button[title="Deploy"],
    div[data-testid="stToolbarActions"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    #MainMenu {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }
    /* Remove adjustment / fullscreen toolbars on graphs */
    .modebar,
    .modebar-container,
    [data-testid="StyledFullScreenButton"],
    button[title="View fullscreen"] {
        display: none !important;
    }
    .block-container {
        padding-top: 0.9rem !important;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .mode-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .mode-demo {
        background-color: rgba(34, 197, 94, 0.16);
        color: #16A34A !important;
        border: 1px solid rgba(34, 197, 94, 0.45);
    }
    .mode-live {
        background-color: rgba(59, 130, 246, 0.18);
        color: #2563EB !important;
        border: 1px solid rgba(59, 130, 246, 0.55);
    }
    .sync-pill-ok {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(34, 197, 94, 0.16);
        color: #16A34A !important;
        border: 1px solid rgba(34, 197, 94, 0.45);
    }
    .sync-pill-local {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(245, 158, 11, 0.15);
        color: #D97706 !important;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .sync-pill-err {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(239, 68, 68, 0.16);
        color: #DC2626 !important;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
</style>
"""

DARK_CSS = """
<style>
    .stApp {
        background-color: #080B12;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background-color: #0D1424;
        border-right: 1px solid rgba(59, 130, 246, 0.20);
    }
    h1, h2, h3, h4, h5 {
        color: #FFFFFF !important;
        letter-spacing: -0.015em;
    }
    .stApp p, .stApp li, .stApp label, .stMarkdown {
        color: #E2E8F0;
    }
    .muted-text {
        color: #94A3B8 !important;
        font-size: 0.92rem;
    }
    .mode-live {
        color: #60A5FA !important;
    }
    .mode-demo {
        color: #22C55E !important;
    }
    div[data-testid="stMetric"] {
        background: #0D1424;
        border: 1px solid rgba(59, 130, 246, 0.24);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.38);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }
    .saas-card {
        background: #0D1424;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        margin-bottom: 0.9rem;
        color: #FFFFFF;
    }
    .saas-card-accent {
        background: #121C30;
        border: 1px solid rgba(59, 130, 246, 0.38);
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 8px 28px rgba(37, 99, 235, 0.14);
        margin-bottom: 0.9rem;
        color: #FFFFFF;
    }
    .hero-title {
        font-size: 2.65rem;
        font-weight: 800;
        line-height: 1.12;
        color: #FFFFFF;
        margin-bottom: 0.85rem;
    }
    .hero-highlight {
        color: #3B82F6;
    }
    .hero-sub {
        font-size: 1.08rem;
        line-height: 1.6;
        color: #94A3B8;
        margin-bottom: 1.3rem;
    }
    .empty-state-box {
        background: #0D1424;
        border: 1px dashed rgba(59, 130, 246, 0.35);
        border-radius: 14px;
        padding: 1.6rem;
        text-align: center;
        margin: 0.8rem 0;
        color: #FFFFFF;
    }
</style>
"""

LIGHT_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #CBD5E1 !important;
    }
    /* Ensure ALL text, numbers, labels, and captions are dark and crisp in Light Mode */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
    .stApp p, .stApp li, .stApp label, .stApp span,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div {
        color: #0F172A !important;
    }
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] *,
    .muted-text {
        color: #475569 !important;
    }
    /* Metric cards: value, label, and deltas */
    div[data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetricLabel"] * {
        color: #475569 !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #0F172A !important;
    }
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] * {
        color: #1E293B !important;
    }
    /* Inputs, selects, dropdown popovers, expanders, alerts, and code blocks */
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    .stDateInput input,
    div[data-baseweb="select"] > div,
    div[data-baseweb="base-input"],
    div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    [data-baseweb="popover"],
    [data-baseweb="popover"] *,
    [data-baseweb="menu"],
    [data-baseweb="menu"] *,
    ul[role="listbox"],
    ul[role="listbox"] li,
    [role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    [role="option"]:hover {
        background-color: #EFF6FF !important;
    }
    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] p,
    div[data-testid="stRadio"] span,
    div[data-testid="stCheckbox"] label,
    div[data-testid="stCheckbox"] p,
    div[data-testid="stCheckbox"] span {
        color: #0F172A !important;
    }
    /* Buttons */
    button[kind="secondary"],
    button[data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
    }
    button[kind="secondary"] *,
    button[data-testid="stBaseButton-secondary"] * {
        color: #0F172A !important;
    }
    button[kind="secondary"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover {
        border-color: #2563EB !important;
        background-color: #EFF6FF !important;
    }
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"],
    button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"] * {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-color: #2563EB !important;
    }
    /* Expanders, tabs, alerts, code, json */
    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary * {
        color: #0F172A !important;
    }
    div[data-testid="stAlert"] {
        background-color: #EFF6FF !important;
        border: 1px solid #93C5FD !important;
        color: #0F172A !important;
    }
    div[data-testid="stAlert"] * {
        color: #0F172A !important;
    }
    div[data-testid="stCodeBlock"],
    .stApp pre,
    .stApp code {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    div[data-testid="stJson"] {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
        padding: 0.5rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }
    button[data-baseweb="tab"] {
        color: #475569 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] * {
        color: #2563EB !important;
    }
    /* Custom SaaS cards */
    .saas-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.9rem;
        color: #0F172A !important;
    }
    .saas-card-accent {
        background: #EFF6FF;
        border: 1px solid #93C5FD;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.08);
        margin-bottom: 0.9rem;
        color: #0F172A !important;
    }
    .hero-title {
        font-size: 2.65rem;
        font-weight: 800;
        line-height: 1.12;
        color: #0F172A !important;
        margin-bottom: 0.85rem;
    }
    .hero-highlight {
        color: #2563EB !important;
    }
    .hero-sub {
        font-size: 1.08rem;
        line-height: 1.6;
        color: #475569 !important;
        margin-bottom: 1.3rem;
    }
    .empty-state-box {
        background: #FFFFFF;
        border: 1px dashed #93C5FD;
        border-radius: 14px;
        padding: 1.6rem;
        text-align: center;
        margin: 0.8rem 0;
        color: #0F172A !important;
    }
    .empty-state-box h4 {
        color: #0F172A !important;
    }
    /* Keep status pills crisp */
    .mode-demo { color: #15803D !important; }
    .mode-live { color: #2563EB !important; }
    .sync-pill-ok { color: #15803D !important; }
    .sync-pill-local { color: #B45309 !important; }
    .sync-pill-err { color: #B91C1C !important; }
</style>
"""


def inject_styles(theme_mode: str = "dark") -> None:
    """Apply AgentLens AI Light or Dark stylesheet, remove empty top bar, and hide graph controls."""
    st.markdown(COMMON_CSS, unsafe_allow_html=True)
    if (theme_mode or "dark").lower() == "light":
        st.markdown(LIGHT_CSS, unsafe_allow_html=True)
    else:
        st.markdown(DARK_CSS, unsafe_allow_html=True)
