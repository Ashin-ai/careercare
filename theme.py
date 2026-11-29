"""
Green & cream look for the Streamlit app.

Colours, fonts and the sidebar come from .streamlit/config.toml; this module
adds the few touches the theme file can't express (header banner, numbered
section headings, card-style metrics, pill tabs).
"""

import html

import streamlit as st

GREEN_900 = "#163A2C"
GREEN_800 = "#1F4D3A"
GREEN_700 = "#2F7A55"
GREEN_300 = "#9CC5A9"
GREEN_100 = "#E4EFE7"
CREAM = "#FBF7EE"
CREAM_2 = "#F4EDDC"
SURFACE = "#FFFDF8"
BORDER = "#E6DCC3"
INK = "#1E2B26"
INK_2 = "#55635C"

CSS = f"""
<style>
/* page width & spacing */
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }}

/* hero banner */
.cc-hero {{
  position: relative; overflow: hidden;
  background: radial-gradient(circle at 85% 0%, rgba(156,197,169,.25), transparent 45%),
              linear-gradient(135deg, {GREEN_800}, {GREEN_900});
  color: {CREAM};
  border-radius: 18px;
  padding: 2rem 2.25rem;
  margin-bottom: 1.5rem;
  box-shadow: 0 10px 30px rgba(31,77,58,.18);
}}
.cc-hero__pill {{
  display: inline-block; font-size: .78rem; font-weight: 600; letter-spacing: .02em;
  padding: .3rem .75rem; border-radius: 999px;
  background: rgba(251,247,238,.12); border: 1px solid rgba(251,247,238,.22);
  margin-bottom: .8rem;
}}
.cc-hero h1 {{
  color: #fff !important; font-size: 2.05rem !important; line-height: 1.2 !important;
  margin: 0 0 .5rem !important; padding: 0 !important;
}}
.cc-hero p {{ color: rgba(251,247,238,.82); max-width: 62ch; margin: 0; font-size: 1rem; }}
.cc-hero__art {{ position: absolute; right: 2rem; top: 50%; transform: translateY(-50%); opacity: .9; }}
@media (max-width: 900px) {{ .cc-hero__art {{ display: none; }} .cc-hero {{ padding: 1.5rem; }} }}

/* numbered section headings inside the profile form */
.cc-section {{ display: flex; align-items: center; gap: .75rem; margin: 1.1rem 0 .35rem; }}
.cc-section__num {{
  flex-shrink: 0; width: 30px; height: 30px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center;
  background: {GREEN_700}; color: #fff; font-weight: 700; font-size: .85rem;
}}
.cc-section__title {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.05rem; color: {GREEN_800}; }}
.cc-section__sub {{ font-size: .85rem; color: {INK_2}; }}

/* form & bordered containers as cards */
[data-testid="stForm"] {{
  background: {SURFACE}; border: 1px solid {BORDER} !important; border-radius: 16px;
  padding: 1.25rem 1.75rem 1.5rem; box-shadow: 0 1px 2px rgba(31,77,58,.05);
}}
[data-testid="stVerticalBlockBorderWrapper"] {{ background: {SURFACE}; }}

/* metrics as cards */
[data-testid="stMetric"] {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-left: 4px solid {GREEN_700};
  border-radius: 12px; padding: .9rem 1.1rem; box-shadow: 0 1px 2px rgba(31,77,58,.05);
}}
[data-testid="stMetricLabel"] p {{ color: {INK_2}; font-weight: 500; }}
[data-testid="stMetricValue"] {{ color: {GREEN_800}; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; }}

/* primary buttons */
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {{
  font-weight: 600; padding: .6rem 1.4rem; box-shadow: 0 2px 6px rgba(31,77,58,.2);
}}

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {{
  gap: .35rem; background: {CREAM_2}; padding: .35rem; border-radius: 12px; width: fit-content; max-width: 100%;
  overflow-x: auto;
}}
.stTabs [data-baseweb="tab"] {{
  height: auto; padding: .55rem 1rem; border-radius: 9px; background: transparent; font-weight: 600;
}}
.stTabs [aria-selected="true"] {{ background: {SURFACE}; color: {GREEN_800}; box-shadow: 0 1px 3px rgba(31,77,58,.12); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* headings in results */
h3, h4 {{ color: {GREEN_800}; }}

/* expanders & status */
[data-testid="stExpander"] details {{ background: {SURFACE}; border-radius: 12px; }}

/* graphviz diagrams sit on cream cards */
[data-testid="stGraphVizChart"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: .5rem; }}

/* links on the dark green sidebar (e.g. the signed-in email) */
[data-testid="stSidebar"] a {{ color: {GREEN_300} !important; }}

/* sidebar brand */
.cc-brand {{ display: flex; align-items: center; gap: .6rem; margin: .25rem 0 1.25rem; }}
.cc-brand__name {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.15rem; color: {CREAM}; }}
.cc-brand__sub {{ font-size: .75rem; color: rgba(251,247,238,.6); }}

/* result summary cards (wrap long role names, unlike st.metric) */
.cc-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1rem; margin: .5rem 0 1.25rem; }}
.cc-card {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: 1rem 1.2rem;
  box-shadow: 0 1px 2px rgba(31,77,58,.05); display: flex; flex-direction: column; gap: .25rem;
}}
.cc-card--hero {{ background: linear-gradient(135deg, {GREEN_800}, {GREEN_700}); border-color: transparent; }}
.cc-card__label {{ font-size: .8rem; font-weight: 600; letter-spacing: .03em; text-transform: uppercase; color: {INK_2}; }}
.cc-card__value {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.45rem; line-height: 1.25; color: {GREEN_800}; }}
.cc-card__note {{ font-size: .85rem; color: {INK_2}; }}
.cc-card--hero .cc-card__label, .cc-card--hero .cc-card__note {{ color: rgba(251,247,238,.75); }}
.cc-card--hero .cc-card__value {{ color: #fff; }}

/* skill pills */
.cc-pills {{ display: flex; flex-wrap: wrap; gap: .45rem; }}
.cc-pill {{
  font-size: .85rem; font-weight: 500; padding: .35rem .8rem; border-radius: 999px;
  background: {GREEN_100}; color: {GREEN_800}; border: 1px solid #CFE2D5;
}}

/* footer */
.cc-footer {{ text-align: center; font-size: .8rem; color: {INK_2}; padding-top: .5rem; }}
</style>
"""

LOGO = f"""
<svg width="36" height="36" viewBox="0 0 40 40" aria-hidden="true">
  <rect width="40" height="40" rx="11" fill="{CREAM}"/>
  <circle cx="20" cy="20" r="11" fill="none" stroke="{GREEN_700}" stroke-width="2.6"/>
  <circle cx="20" cy="20" r="5.5" fill="none" stroke="{GREEN_700}" stroke-width="2.6"/>
  <circle cx="20" cy="20" r="1.8" fill="{GREEN_700}"/>
  <path d="M27 13 33 7M29 7h4v4" stroke="{GREEN_800}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
</svg>
"""

HERO_ART = f"""
<svg class="cc-hero__art" width="190" height="130" viewBox="0 0 190 130" aria-hidden="true">
  <path d="M10 115 C 50 110, 60 70, 95 68 S 150 40, 175 15" stroke="{GREEN_300}" stroke-width="3" stroke-dasharray="6 7" fill="none" stroke-linecap="round"/>
  <circle cx="10" cy="115" r="7" fill="{CREAM}"/>
  <circle cx="95" cy="68" r="7" fill="{GREEN_300}"/>
  <path d="M168 8 h14 l-4 6 4 6 h-14 z" fill="#D9A93E"/>
  <line x1="168" y1="8" x2="168" y2="34" stroke="{CREAM}" stroke-width="2.5" stroke-linecap="round"/>
</svg>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle, pill="AI career guidance"):
    st.markdown(
        f'<div class="cc-hero">{HERO_ART}<span class="cc-hero__pill">{pill}</span>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def section(num, title, subtitle=""):
    sub = f'<div class="cc-section__sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="cc-section"><span class="cc-section__num">{num}</span>'
        f'<div><div class="cc-section__title">{title}</div>{sub}</div></div>',
        unsafe_allow_html=True,
    )


def pills(items):
    chips = "".join(f'<span class="cc-pill">{html.escape(str(i))}</span>' for i in items)
    st.markdown(f'<div class="cc-pills">{chips}</div>', unsafe_allow_html=True)


def cards(items, highlight_first=True):
    """items: list of (label, value, note); the first card is highlighted by default."""
    html_cards = "".join(
        f'<div class="cc-card{" cc-card--hero" if i == 0 and highlight_first else ""}"><span class="cc-card__label">{label}</span>'
        f'<span class="cc-card__value">{value}</span><span class="cc-card__note">{note}</span></div>'
        for i, (label, value, note) in enumerate(items)
    )
    st.markdown(f'<div class="cc-cards">{html_cards}</div>', unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown(
        f'<div class="cc-brand">{LOGO}<div><div class="cc-brand__name">CareerCare</div>'
        f'<div class="cc-brand__sub">AI career recommendations</div></div></div>',
        unsafe_allow_html=True,
    )
