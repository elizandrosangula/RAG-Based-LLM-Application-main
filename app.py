"""Streamlit web application (C4 L2 "Web Application", dissertation Section 5.4).

Run with:  streamlit run app.py

All RAG logic lives in the ``src`` package; this file only handles the UI,
caching of heavy resources and session state. Layout: an institutional header,
an "Ask" tab (question, examples, answer, sources, metrics), a "Diagnostics"
tab (retrieval and reranking details) and a sidebar with the knowledge base and
the search options. Everything is served locally: no external fonts, CDNs or scripts.
"""

# ----- Dependencies ----- #
import os

os.environ.setdefault("USE_TF", "0")  # never import TensorFlow through transformers

import base64
import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw  # Pillow ships with Streamlit

# Workaround for Streamlit's file watcher inspecting torch.classes.
torch.classes.__path__ = []

from src import config, ingestion, ollama_manager, reranker, vectorstore  # noqa: E402
from src.llm import LLMError  # noqa: E402
from src.pipeline import RAGPipeline, RetrievalSettings  # noqa: E402
from src.vectorstore import EmbeddingError  # noqa: E402


def favicon() -> Image.Image:
    """Browser-tab icon drawn locally (a page on INPI blue): no emoji font, no icon CDN."""
    s = 4  # drawn at 4x and downscaled for smooth edges
    img = Image.new("RGBA", (64 * s, 64 * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, 64 * s - 1, 64 * s - 1), radius=14 * s, fill=(0, 112, 173, 255))
    draw.rounded_rectangle((17 * s, 11 * s, 47 * s, 53 * s), radius=4 * s, fill=(255, 255, 255, 255))
    for y, right in ((21, 41), (29, 41), (37, 35)):
        draw.rounded_rectangle((23 * s, y * s, right * s, (y + 3) * s), radius=6, fill=(0, 112, 173, 255))
    return img.resize((64, 64), Image.Resampling.LANCZOS)


st.set_page_config(page_title="RAG System for INPI", page_icon=favicon(), layout="wide")

APP_DIR = Path(__file__).resolve().parent
# Optional local logo (never fetched from the web); a generic emblem and monogram are shown otherwise.
LOGO_FILES = ("assets/inpi_logo.svg", "assets/inpi_logo.png")
HISTORY_LIMIT = 8  # answers kept in the session history

# Example questions from the evaluation corpus (3 PT + 1 EN, the EN one shows the
# cross-lingual cosine fallback). Value = question sent, label = text of the pill.
EXAMPLE_QUESTIONS = {
    "Que metodologia de gestão de projeto é imposta pelo requisito [REQ083]?": "PT · Metodologia exigida no [REQ083]",
    "Quantos domínios de referência tecnológica define o IGFEJ e quantas tecnologias recomenda por domínio?": (
        "PT · Domínios tecnológicos do IGFEJ"
    ),
    "Que protocolo é utilizado para a interoperabilidade com a gestão documental?": "PT · Protocolo da gestão documental",
    "What ESB technology is used for interoperability with external systems?": "EN · ESB for external systems",
}

# ----- Icons ----- #
# Monochrome line icons on a 24x24 grid, drawn inline (stroke = currentColor): nothing is fetched.
ICONS = {
    "activity": '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    "alert": '<path d="M12 4l9 16H3z"/><path d="M12 10v4.5M12 17.5v.01"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "ban": '<circle cx="12" cy="12" r="9"/><path d="M5.6 5.6l12.8 12.8"/>',
    "book": '<path d="M3 5.5c3-1.2 6-1.2 9 .8 3-2 6-2 9-.8V19c-3-1.2-6-1.2-9 .8-3-2-6-2-9-.8z"/><path d="M12 6.3v13.5"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h8"/>',
    "cpu": (
        '<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '<path d="M10 10h4v4h-4zM9.5 3v3M14.5 3v3M9.5 18v3M14.5 18v3M3 9.5h3M3 14.5h3M18 9.5h3M18 14.5h3"/>'
    ),
    "cut": '<circle cx="6.5" cy="7" r="2.5"/><circle cx="6.5" cy="17" r="2.5"/><path d="M8.6 8.4L20 17M8.6 15.6L20 7"/>',
    "doc": (
        '<path d="M7 3h7l5 5v12a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/>'
        '<path d="M14 3v5h5M9 13h6M9 17h6"/>'
    ),
    "download": '<path d="M12 4v11M7.5 10.5L12 15l4.5-4.5M4 17v1.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V17"/>',
    "filter": '<path d="M4 5h16l-6 7.5V19l-4 1.5v-8z"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><ellipse cx="12" cy="12" rx="3.8" ry="9"/>',
    "hash": '<path d="M5 9h14M5 15h14M10 4l-2 16M16 4l-2 16"/>',
    "layers": '<path d="M12 3l9 4.5-9 4.5-9-4.5z"/><path d="M3 12l9 4.5 9-4.5"/><path d="M3 16.5l9 4.5 9-4.5"/>',
    "message": (
        '<path d="M5 4.5h14A1.5 1.5 0 0 1 20.5 6v9a1.5 1.5 0 0 1-1.5 1.5h-9L5.5 20v-3.5H5A1.5 1.5 0 0 1 3.5 15V6'
        'A1.5 1.5 0 0 1 5 4.5z"/>'
    ),
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/>',
    "shield": '<path d="M12 3l7.5 3v5.5c0 4.5-3.2 7.8-7.5 9.5-4.3-1.7-7.5-5-7.5-9.5V6z"/><path d="M9 12l2 2 4-4"/>',
    "skip": '<path d="M6 5l9 7-9 7z"/><path d="M18 5v14"/>',
    "spark": '<path d="M12 3.5l1.9 6.6 6.6 1.9-6.6 1.9-1.9 6.6-1.9-6.6-6.6-1.9 6.6-1.9z"/>',
    "upload": '<path d="M12 15V4M7.5 8.5L12 4l4.5 4.5M4 15v3.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V15"/>',
}
SVG_ATTRS = 'viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'


def icon(name: str, size: int = 16) -> str:
    """Inline SVG icon on one line, so it can sit inside single-line HTML."""
    return (
        f'<svg class="ic" width="{size}" height="{size}" {SVG_ATTRS} stroke="currentColor" aria-hidden="true">'
        f"{ICONS[name]}</svg>"
    )


def icon_url(name: str) -> str:
    """The same icon as a data: URI, for CSS masks."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" {SVG_ATTRS} stroke="#000">{ICONS[name]}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode("ascii")


# Widget labels (tabs, buttons) cannot hold HTML: their icons are CSS masks painted in the text colour.
LABEL_ICONS = {
    '.stTabs [data-baseweb="tab"]:nth-of-type(1) p::before': "message",
    '.stTabs [data-baseweb="tab"]:nth-of-type(2) p::before': "activity",
    '.st-key-ask_card [data-testid="stFormSubmitButton"] p::after': "arrow",
    '.st-key-answer_actions [data-testid="stPopoverButton"] p::before': "copy",
    '.st-key-answer_actions [data-testid="stDownloadButton"] p::before': "download",
}


def label_icon_css() -> str:
    base = (
        'content: ""; display: inline-block; width: 15px; height: 15px; vertical-align: -2px; '
        "background-color: currentColor; -webkit-mask: var(--mask) center / contain no-repeat; "
        "mask: var(--mask) center / contain no-repeat;"
    )
    rules = "\n".join(
        f'{selector} {{ {base} --mask: url("{icon_url(name)}"); '
        f'margin-{"left" if selector.endswith("::after") else "right"}: 7px; }}'
        for selector, name in LABEL_ICONS.items()
    )
    return f"<style>\n{rules}\n</style>"


# ----- Styles ----- #
# INPI corporate blue (#0070AD, Section 5.4) with navy accents; system fonts only (nothing is downloaded).

CUSTOM_CSS = """
<style>
    :root {
        --inpi: #0070AD; --inpi-dark: #00529B; --navy: #002B54;
        --inpi-soft: #EBF5FB; --inpi-ring: rgba(0, 112, 173, 0.16);
        --bg: #F6F8FC; --surface: #FFFFFF; --surface-subtle: #F8FAFC;
        --ink: #0F172A; --text: #1E293B; --muted: #64748B; --line: #E2E8F0; --line-strong: #CBD5E1;
        --ok: #059669; --ok-bg: #ECFDF5; --warn: #D97706; --warn-bg: #FFFBEB; --err: #DC2626; --err-bg: #FEF2F2;
        --card-border: 1px solid rgba(15, 23, 42, 0.08);
        --card-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px -6px rgba(15, 23, 42, 0.07);
        --ease: cubic-bezier(0.2, 0.8, 0.2, 1);
        --font-sans: "Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system,
            "Helvetica Neue", Arial, sans-serif;
        --font-mono: "Cascadia Code", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Base: system fonts and a faint brand wash at the top of the page */
    .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp summary,
    .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stFileUploaderDropzoneInstructions"] {
        font-family: var(--font-sans);
    }
    .stApp {
        background: radial-gradient(ellipse 80% 32% at 50% 0%, rgba(0, 112, 173, 0.06), transparent 70%), var(--bg) !important;
    }
    .ic { display: inline-block; flex-shrink: 0; vertical-align: -0.18em; }
    .num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

    /* Streamlit chrome: keep the sidebar toggle, hide the toolbar and footer */
    [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; pointer-events: none; }
    header[data-testid="stHeader"] * { pointer-events: auto; }
    [data-testid="stMainBlockContainer"] { padding-top: 2.6rem; padding-bottom: 2rem; max-width: 1320px; }
    /* Padded cards: Streamlit sizes their elements to the card's outer width (padding included) */
    .st-key-hero [data-testid="stElementContainer"], .st-key-ask_card [data-testid="stElementContainer"],
    .st-key-answer_card [data-testid="stElementContainer"],
    .st-key-hero .stMarkdown, .st-key-ask_card .stMarkdown, .st-key-answer_card .stMarkdown { width: 100% !important; }
    [data-testid="stSidebarHeader"] { height: 2.2rem; padding-top: 0.6rem; padding-bottom: 0; }
    [data-testid="stSidebarUserContent"] { padding-top: 0.4rem; }

    /* Institutional header */
    .st-key-hero {
        background: radial-gradient(circle at 88% 15%, rgba(255, 255, 255, 0.14), transparent 45%),
                    linear-gradient(125deg, #002347 0%, #004687 55%, #0070AD 100%);
        border-radius: 18px; padding: 22px 26px; margin-bottom: 8px;
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.14), 0 14px 34px -14px rgba(0, 35, 71, 0.5);
    }
    .hero { display: flex; align-items: center; gap: 18px; }
    .brand-mark {
        flex-shrink: 0; width: 64px; height: 64px; border-radius: 15px; background: #FFFFFF; color: var(--navy);
        display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
        box-shadow: 0 8px 20px -8px rgba(0, 0, 0, 0.45);
    }
    .brand-mark .ic { color: var(--inpi); }
    .monogram {
        font-size: 12.5px; font-weight: 800; letter-spacing: 0.1em; line-height: 1; color: var(--navy);
        padding: 0 0 3px 0.1em; border-bottom: 2px solid var(--inpi);
    }
    .brand-logo { flex-shrink: 0; height: 64px; max-width: 180px; background: #FFFFFF; border-radius: 12px; padding: 6px 10px; }
    .hero-eyebrow {
        color: rgba(255, 255, 255, 0.68); font-size: 11px; font-weight: 700; letter-spacing: 0.12em;
        text-transform: uppercase; margin-bottom: 2px;
    }
    .hero-title { color: #FFFFFF; font-size: 25px; font-weight: 700; line-height: 1.2; letter-spacing: -0.01em; }
    .hero-subtitle { color: rgba(255, 255, 255, 0.8); font-size: 14px; margin-top: 3px; }
    .hero-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .hero-chip {
        display: inline-flex; align-items: center; gap: 8px; color: #FFFFFF; font-size: 12px; font-weight: 600;
        padding: 4px 11px; border-radius: 999px; background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(255, 255, 255, 0.2); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; background: #CBD5E1; }
    .dot.ok { background: #10B981; } .dot.warn { background: #F59E0B; } .dot.err { background: #EF4444; }
    .hero-chip .dot { width: 8px; height: 8px; }
    .hero-chip .dot.ok { background: #34D399; box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.25); }
    .hero-chip .dot.warn { background: #FBBF24; box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.25); }
    .hero-chip .dot.err { background: #F87171; box-shadow: 0 0 0 3px rgba(248, 113, 113, 0.25); }
    .st-key-hero button {
        background: rgba(255, 255, 255, 0.1); color: #FFFFFF; border: 1px solid rgba(255, 255, 255, 0.3);
        border-radius: 10px; backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
        transition: background 180ms var(--ease), border-color 180ms var(--ease);
    }
    .st-key-hero button:hover, .st-key-hero button:focus:not(:active), .st-key-hero button:active {
        background: rgba(255, 255, 255, 0.2); color: #FFFFFF; border-color: rgba(255, 255, 255, 0.6);
    }
    .st-key-hero button p { color: #FFFFFF; font-weight: 600; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { height: 46px; padding: 0 16px; background: transparent; }
    .stTabs [data-baseweb="tab"] p { font-size: 15px; font-weight: 600; color: var(--muted); transition: color 180ms var(--ease); }
    .stTabs [data-baseweb="tab"]:hover p { color: var(--text); }
    .stTabs [aria-selected="true"] p, .stTabs [aria-selected="true"]:hover p { color: var(--inpi); }
    .stTabs [data-baseweb="tab-highlight"] { background-color: var(--inpi); height: 2.5px; border-radius: 2px; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* Cards */
    .st-key-ask_card, .st-key-answer_card {
        background: var(--surface); border: var(--card-border); border-radius: 16px;
        padding: 20px 22px; margin-bottom: 14px; box-shadow: var(--card-shadow);
    }
    .section-title { display: flex; align-items: center; gap: 9px; font-size: 18px; font-weight: 700; color: var(--ink); margin: 0; }
    .section-title .ic { color: var(--inpi); }
    .section-sub { font-size: 13px; color: var(--muted); margin: 3px 0 12px 0; }

    /* Ask card */
    .st-key-ask_card div[data-baseweb="input"] {
        border: 1px solid var(--line-strong); border-radius: 12px; background: var(--surface); min-height: 48px;
        transition: border-color 180ms var(--ease), box-shadow 180ms var(--ease);
    }
    .st-key-ask_card div[data-baseweb="input"]:hover { border-color: #94A3B8; }
    .st-key-ask_card div[data-baseweb="input"]:focus-within { border-color: var(--inpi); box-shadow: 0 0 0 4px var(--inpi-ring); }
    .st-key-ask_card div[data-baseweb="input"] > div, .st-key-ask_card input { background: transparent; }
    .st-key-ask_card input { font-size: 16px; color: var(--ink); }
    .st-key-ask_card input::placeholder { color: #94A3B8; }
    .st-key-ask_card [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(180deg, #0070AD 0%, #005E99 100%); color: #FFFFFF; border: 1px solid #005E99;
        border-radius: 12px; height: 48px;
        box-shadow: 0 1px 2px rgba(0, 43, 84, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.14);
        transition: filter 180ms var(--ease), box-shadow 180ms var(--ease), transform 180ms var(--ease);
    }
    .st-key-ask_card [data-testid="stFormSubmitButton"] > button:hover {
        filter: brightness(1.07); color: #FFFFFF; border-color: #005E99; box-shadow: 0 6px 16px -6px rgba(0, 112, 173, 0.55);
    }
    .st-key-ask_card [data-testid="stFormSubmitButton"] > button:focus:not(:active) { color: #FFFFFF; border-color: #005E99; }
    .st-key-ask_card [data-testid="stFormSubmitButton"] > button:focus-visible { box-shadow: 0 0 0 4px var(--inpi-ring); }
    .st-key-ask_card [data-testid="stFormSubmitButton"] > button:active { transform: translateY(1px); color: #FFFFFF; }
    .st-key-ask_card [data-testid="stFormSubmitButton"] p { font-size: 15px; font-weight: 600; color: #FFFFFF; }
    .st-key-ask_card [data-testid="stWidgetLabel"] p {
        font-size: 11px; color: var(--muted); font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    }
    .st-key-ask_card [data-testid="stBaseButton-pills"], .st-key-ask_card [data-testid="stBaseButton-pillsActive"] {
        background: var(--surface-subtle); border: 1px solid var(--line); color: #334155; border-radius: 999px;
        transition: background 180ms var(--ease), border-color 180ms var(--ease), color 180ms var(--ease);
    }
    .st-key-ask_card [data-testid="stBaseButton-pills"]:hover, .st-key-ask_card [data-testid="stBaseButton-pillsActive"] {
        background: var(--inpi-soft); color: var(--inpi-dark); border-color: #7DD3FC;
    }
    .st-key-ask_card [data-testid="stBaseButton-pills"] p, .st-key-ask_card [data-testid="stBaseButton-pillsActive"] p {
        font-size: 13px; font-weight: 500;
    }
    .settings-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: 12px; font-size: 12px; }
    .settings-row .lbl { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-weight: 600; margin-right: 2px; }
    .set-chip {
        background: var(--inpi-soft); color: var(--inpi-dark); border: 1px solid #BAE6FD;
        padding: 2px 9px; border-radius: 999px; font-weight: 600;
    }

    /* Answer card */
    .answer-head {
        display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
        padding-bottom: 12px; border-bottom: 1px solid #EEF2F6;
    }
    .answer-title { display: inline-flex; align-items: center; gap: 10px; font-size: 18px; font-weight: 700; color: var(--ink); }
    .ic-tile {
        width: 30px; height: 30px; border-radius: 9px; background: var(--inpi-soft); color: var(--inpi);
        display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; }
    .badge {
        display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 600; white-space: nowrap;
        padding: 4px 10px; border-radius: 999px; border: 1px solid transparent;
    }
    .badge .num { font-size: 11.5px; opacity: 0.85; }
    .conf-high { background: var(--ok-bg); color: #047857; border-color: #A7F3D0; }
    .conf-medium { background: var(--warn-bg); color: #B45309; border-color: #FDE68A; }
    .conf-low { background: var(--err-bg); color: #B91C1C; border-color: #FECACA; }
    .conf-na { background: var(--surface-subtle); color: #475569; border-color: var(--line); }
    .conf-high .dot { background: var(--ok); } .conf-medium .dot { background: var(--warn); } .conf-low .dot { background: var(--err); }
    .badge-xl { background: #F0F9FF; color: #075985; border-color: #BAE6FD; }
    .badge-warn { background: var(--warn-bg); color: #B45309; border-color: #FDE68A; }
    .st-key-answer_body, .st-key-answer_body_abstained {
        border-radius: 12px; padding: 18px 22px; margin-top: 14px; font-size: 16px; line-height: 1.68;
    }
    .st-key-answer_body { background: #FAFDFE; border: 1px solid #D8EAF8; border-left: 3px solid var(--inpi); color: var(--ink); }
    .st-key-answer_body_abstained { background: var(--warn-bg); border: 1px solid #FDE68A; border-left: 3px solid #F59E0B; color: #7C2D12; }
    .st-key-answer_body p, .st-key-answer_body li, .st-key-answer_body_abstained p { line-height: 1.68; }
    .answer-note {
        display: flex; align-items: center; gap: 8px; font-size: 13px; color: #9A3412; background: #FFF7ED;
        border: 1px solid #FED7AA; border-radius: 10px; padding: 7px 11px; margin-top: 10px;
    }
    .st-key-answer_actions { flex-direction: row !important; flex-wrap: wrap; align-items: center; gap: 8px !important; margin-top: 4px; }
    .st-key-answer_card .st-key-answer_actions > div { width: auto !important; flex: 0 0 auto; }
    .st-key-answer_card .st-key-answer_actions > div:last-child { flex: 1 1 260px; }
    .st-key-answer_actions .stDownloadButton { width: auto !important; }
    .st-key-answer_actions [data-testid="stPopoverButton"], .st-key-answer_actions [data-testid="stDownloadButton"] button {
        min-height: 34px; padding: 0 12px; border-radius: 9px; border: 1px solid var(--line); background: var(--surface);
        color: #334155; transition: background 180ms var(--ease), border-color 180ms var(--ease), color 180ms var(--ease);
    }
    .st-key-answer_actions [data-testid="stPopoverButton"]:hover, .st-key-answer_actions [data-testid="stDownloadButton"] button:hover {
        background: var(--inpi-soft); border-color: #7DD3FC; color: var(--inpi-dark);
    }
    .st-key-answer_actions [data-testid="stPopoverButton"] p, .st-key-answer_actions [data-testid="stDownloadButton"] p {
        font-size: 13px; font-weight: 600;
    }
    .answer-foot { display: flex; align-items: center; justify-content: flex-end; gap: 6px; font-size: 12px; color: var(--muted); text-align: right; }
    .answer-foot .ic { color: #94A3B8; }
    [data-testid="stPopoverBody"] { border-radius: 12px; }

    /* Section heads (sources, diagnostics) */
    .section-head { display: flex; align-items: center; gap: 8px; margin: 18px 0 10px 0; flex-wrap: wrap; }
    .section-head .title { font-size: 16px; font-weight: 700; color: var(--ink); }
    .section-head > .ic { color: var(--inpi); }
    .step-no {
        font-family: var(--font-mono); font-size: 11px; font-weight: 700; color: var(--inpi-dark);
        background: var(--inpi-soft); border: 1px solid #BAE6FD; padding: 1px 7px; border-radius: 6px;
    }
    .count {
        font-size: 12px; font-weight: 700; color: var(--inpi-dark); background: var(--inpi-soft);
        padding: 1px 8px; border-radius: 999px; font-variant-numeric: tabular-nums;
    }
    .muted-note { font-size: 12px; color: var(--muted); }

    /* Sources */
    .src-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-bottom: 10px; }
    .src-card, .metric-card {
        background: var(--surface); border: var(--card-border); box-shadow: var(--card-shadow);
        transition: transform 180ms var(--ease), border-color 180ms var(--ease), box-shadow 180ms var(--ease);
    }
    .src-card:hover, .metric-card:hover {
        transform: translateY(-2px); border-color: #BAE6FD;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 12px 28px -12px rgba(0, 112, 173, 0.28);
    }
    .src-card { border-radius: 14px; padding: 14px 16px; display: flex; flex-direction: column; gap: 9px; }
    .src-top { display: flex; align-items: center; gap: 8px; min-width: 0; }
    .src-n {
        flex-shrink: 0; width: 24px; height: 24px; border-radius: 7px; background: var(--inpi); color: #FFFFFF;
        display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: 12px;
        font-family: var(--font-mono);
    }
    .src-doc { flex: 1; min-width: 0; font-weight: 600; color: var(--ink); font-size: 14px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .chip {
        display: inline-block; font-family: var(--font-mono); font-size: 11px; font-weight: 600; white-space: nowrap;
        padding: 2px 7px; border-radius: 6px; background: #EEF4FF; color: #1E40AF;
    }
    .src-tags { display: flex; flex-wrap: wrap; gap: 4px; }
    .src-snippet { color: #475569; font-size: 13px; line-height: 1.55; flex-grow: 1; }
    .score-label { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); }
    .score-label b { color: var(--ink); font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
    .bar { height: 5px; background: #EEF2F6; border-radius: 999px; overflow: hidden; margin-top: 5px; }
    .fill { height: 100%; border-radius: 999px; background: #94A3B8; }
    .fill.high { background: #10B981; } .fill.medium { background: #F59E0B; } .fill.low { background: #EF4444; }
    .passage { border: 1px solid var(--line); border-radius: 10px; background: var(--surface-subtle); padding: 10px 14px; margin-bottom: 10px; }
    .passage-head { display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600; color: var(--ink); margin-bottom: 6px; }
    .passage-text { font-size: 13px; line-height: 1.6; color: #334155; overflow-wrap: anywhere; }

    /* Metrics */
    .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 6px 0 14px 0; }
    .metric-card { border-radius: 14px; padding: 12px 14px; }
    .metric-label {
        display: flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700; letter-spacing: 0.07em;
        text-transform: uppercase; color: var(--muted);
    }
    .metric-label .ic { color: var(--inpi); }
    .metric-value {
        font-family: var(--font-mono); font-size: 19px; font-weight: 700; color: var(--navy); margin-top: 5px;
        font-variant-numeric: tabular-nums; letter-spacing: -0.01em;
    }
    .metric-sub { font-size: 12px; color: var(--muted); margin-top: 1px; }

    /* Empty state */
    .empty-state { background: var(--surface); border: var(--card-border); border-radius: 16px; padding: 20px 22px; box-shadow: var(--card-shadow); }
    .empty-title { font-size: 11px; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); margin-bottom: 14px; }
    .steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 18px; }
    .step { display: flex; gap: 12px; align-items: flex-start; font-size: 13px; color: #475569; line-height: 1.55; }
    .step b { color: var(--ink); font-size: 14px; }
    .step-ic {
        flex-shrink: 0; width: 38px; height: 38px; border-radius: 11px; background: var(--inpi-soft); color: var(--inpi);
        display: flex; align-items: center; justify-content: center;
    }
    .step-n { font-family: var(--font-mono); font-size: 11px; font-weight: 700; color: #94A3B8; margin-right: 4px; }

    /* Progress (st.status) */
    .pstep { display: flex; align-items: center; gap: 8px; font-size: 14px; color: var(--text); padding: 1px 0; }
    .pstep .ic { color: var(--ok); } .pstep.skip .ic { color: var(--muted); } .pstep.stop .ic { color: var(--warn); }
    .pstep .ms { font-family: var(--font-mono); font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }

    /* Session history */
    .st-key-history_list button {
        justify-content: flex-start; text-align: left; border-radius: 10px; border: 1px solid var(--line);
        background: var(--surface); min-height: 38px;
    }
    .st-key-history_list button div { justify-content: flex-start; text-align: left; }
    .st-key-history_list button p { font-size: 13px; }
    .st-key-history_list button:hover { border-color: #7DD3FC; background: var(--inpi-soft); color: var(--inpi-dark); }
    .st-key-history_list button:disabled { background: var(--inpi-soft); border-color: #BAE6FD; color: var(--inpi-dark); opacity: 1; }

    /* Diagnostics */
    .kv-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 8px; }
    @media (max-width: 900px) { .kv-grid { grid-template-columns: 1fr; } }
    .kv.wide { grid-column: 1 / -1; }
    .kv { background: var(--surface); border: var(--card-border); border-radius: 12px; padding: 10px 14px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
    .kv .k { font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
    .kv .v {
        font-family: var(--font-mono); font-size: 13.5px; color: var(--ink); font-weight: 600; margin-top: 3px;
        overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
    }
    .diag-question { font-size: 14px; color: var(--text); margin: 0 0 12px 0; }

    /* Expanders */
    [data-testid="stExpander"] details { border-radius: 12px; border: 1px solid var(--line); background: var(--surface); }
    [data-testid="stExpander"] summary:hover p { color: var(--inpi); }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
    .sb-head { margin: 6px 0 12px 0; padding-bottom: 10px; border-bottom: 1px solid var(--line); }
    .sb-head-row { display: flex; align-items: center; gap: 8px; color: var(--navy); }
    .sb-title { font-size: 11px; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: var(--navy); }
    .sb-sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
    .sb-spacer { height: 18px; }
    .sb-status { background: var(--surface-subtle); border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; margin: 14px 0 10px 0; }
    .sb-status-title {
        display: flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700; letter-spacing: 0.08em;
        text-transform: uppercase; color: var(--muted); margin-bottom: 4px;
    }
    .status-row {
        display: flex; justify-content: space-between; gap: 8px; align-items: center;
        padding: 5px 0; font-size: 12.5px; color: #475569; border-bottom: 1px solid #EEF2F6;
    }
    .status-row:last-child { border-bottom: none; }
    .status-row .k { display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }
    .status-row .v { color: var(--text); font-weight: 600; text-align: right; }
    .status-badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
    .status-badge.warn { background: var(--warn-bg); color: #B45309; border: 1px solid #FDE68A; }
    .status-badge.err { background: var(--err-bg); color: #B91C1C; border: 1px solid #FECACA; }
    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed var(--line-strong); background: var(--surface-subtle); border-radius: 12px;
        transition: border-color 180ms var(--ease), background 180ms var(--ease);
    }
    [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--inpi); background: var(--inpi-soft); }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: 13.5px; font-weight: 600; color: var(--text); }

    /* Footer */
    .app-footer { display: flex; align-items: center; justify-content: center; gap: 6px; font-size: 12px; color: var(--muted); margin-top: 28px; }
    .app-footer .ic { color: #94A3B8; }
</style>
"""

# ----- Cached resources ----- #


@st.cache_resource(show_spinner=False)
def get_chroma_client():
    return vectorstore.get_client(config.VECTOR_DB_PATH)


@st.cache_resource(show_spinner=False)
def get_embedding_function():
    return vectorstore.OllamaEmbeddingClient()


@st.cache_resource(show_spinner="Loading the cross-encoder reranker (first query only)…")
def get_reranker_model():
    return reranker.load_cross_encoder()


@st.cache_data(ttl=15, show_spinner=False)
def get_ollama_status():
    return ollama_manager.get_status()


def get_collection():
    return vectorstore.get_collection(get_chroma_client(), embedding_function=get_embedding_function())


# ----- Helpers ----- #


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def format_timestamp(iso_value: str | None) -> str:
    if not iso_value:
        return "—"
    try:
        return datetime.fromisoformat(iso_value).astimezone().strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return iso_value


def flash(message: str, kind: str = "success") -> None:
    st.session_state.flash = (kind, message)


def show_flash() -> None:
    item = st.session_state.pop("flash", None)
    if item:
        kind, message = item
        getattr(st.sidebar, kind, st.sidebar.info)(message)


def level_class(label: str) -> str:
    """CSS level of a confidence label (High / Medium / Low / anything else)."""
    return {"High": "high", "Medium": "medium", "Low": "low"}.get(label, "na")


RESULT_KEYS = ("answer", "sources", "metadata", "retrieved_details", "rerank_details")


def init_session_state() -> None:
    defaults = {
        **{key: None for key in RESULT_KEYS},
        "last_ingestion": None,
        "ollama_autostart_done": False,
        "history": [],  # previous answers of this session, newest first
        "history_seq": 0,
        "current_entry": None,  # history id of the answer on screen
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def clear_results(include_ingestion: bool = False) -> None:
    """Forget the last answer (and optionally the ingestion preview and the history) after the KB changes."""
    for key in RESULT_KEYS:
        st.session_state[key] = None
    st.session_state.current_entry = None
    if include_ingestion:
        st.session_state.last_ingestion = None
        st.session_state.history = []


def remember_result() -> None:
    """Add the stored answer to the session history (newest first, at most HISTORY_LIMIT entries)."""
    st.session_state.history_seq += 1
    entry = {"id": st.session_state.history_seq, **{key: st.session_state[key] for key in RESULT_KEYS}}
    st.session_state.history = [entry, *st.session_state.history][:HISTORY_LIMIT]
    st.session_state.current_entry = entry["id"]


def restore_entry(entry_id: int) -> None:
    """History callback: show a previous answer again, without calling the LLM."""
    entry = next((e for e in st.session_state.history if e["id"] == entry_id), None)
    if entry is None:
        return
    for key in RESULT_KEYS:
        st.session_state[key] = entry[key]
    st.session_state.current_entry = entry_id
    st.session_state.question_input = entry["metadata"]["question"]


def ensure_ollama() -> ollama_manager.OllamaStatus:
    status = get_ollama_status()
    if not status.api_available and config.AUTO_START_OLLAMA and not st.session_state.ollama_autostart_done:
        st.session_state.ollama_autostart_done = True
        with st.spinner("Starting the local Ollama server…"):
            status = ollama_manager.ensure_ollama_running()
        get_ollama_status.clear()
    return status


def use_example() -> None:
    """Pill callback: copy the example into the question box and ask it once (no extra rerun)."""
    choice = st.session_state.get("example_pill")
    if choice:
        st.session_state.question_input = choice
        st.session_state.pending_question = choice
    st.session_state.example_pill = None  # clear the selection so the same example can be asked again


# ----- About dialog ----- #


@st.dialog("About this system", width="large")
def show_about() -> None:
    st.markdown(
        f"""
**RAG System for INPI** is the prototype developed for the MSc dissertation
*Retrieval-Augmented Generation for corporate knowledge access* (IST). It answers questions
about internal documentation **only from the indexed documents**, citing document and page.

**Architecture (C4 / Chapter 4)**

1. **Ingestion** — PDF → PyMuPDF → chunking (recursive {config.DEFAULT_CHUNK_SIZE}/{config.DEFAULT_CHUNK_OVERLAP}
   characters, identifier-preserving, or `$` delimiter for `RAG*` files) → metadata enrichment →
   `{config.EMBEDDING_MODEL}` embeddings ({config.EMBEDDING_DIMENSIONS}d) → ChromaDB (HNSW, cosine).
2. **Retrieval** — the question is embedded with the same model → top-{config.EMBEDDING_TOP_K} cosine search
   (optional metadata filters).
3. **Reranking** — cross-encoder `{config.RERANK_MODEL_HF_ID}` scores each (question, chunk) pair; the
   logit is converted to a relevance score in [0, 1] with a sigmoid and the top-{config.RERANK_TOP_K} are kept.
   With *Abstain below threshold* enabled (off by default), if the best score is below
   {config.SIMILARITY_THRESHOLD:.2f} the system **abstains** instead of answering; otherwise the LLM is
   instructed to answer only from the passages and to say when the answer is not in them.
   The cross-encoder is English-only: when the question and the documents are in different languages
   the system uses cosine similarity (threshold {config.CROSS_LINGUAL_COSINE_THRESHOLD:.2f}) or, optionally,
   translates the query locally before reranking.
4. **Generation** — `{config.LLM_MODEL}` (temperature {config.LLM_TEMPERATURE}) with anti-hallucination rules,
   streamed token by token; answers are capped at {config.LLM_NUM_PREDICT} tokens.

**Privacy (RGPD / RNF-03)**

- 100% local: the LLM and the embeddings run in Ollama on `localhost`; vectors are stored on disk.
- No external APIs; ChromaDB telemetry is disabled.
- The reranker is loaded from the local folder `ms-marco-MiniLM-L-6-v2/` (or the local Hugging Face cache);
  only a one-time download of model weights is ever needed.
- CPU-only: no GPU is required.

**Confidence indicator** — based on the calibrated relevance of the best supporting chunk:
High ≥ {config.CONFIDENCE_HIGH:.2f}, Medium ≥ {config.CONFIDENCE_MEDIUM:.2f}, Low otherwise.

**Limitations** — prototype with a 3B-parameter model on CPU; PDF only (no OCR); answers must be
verified against the cited sources.
"""
    )


# ----- Header ----- #


def logo_html() -> str:
    for relative in LOGO_FILES:
        path = APP_DIR / relative
        if path.is_file():
            mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            return f'<img class="brand-logo" src="data:{mime};base64,{data}" alt="INPI">'
    # Generic emblem (an open book) and a monogram: not the institute's logo.
    return f'<div class="brand-mark" aria-hidden="true">{icon("book", 22)}<span class="monogram">INPI</span></div>'


def hero_html(status: ollama_manager.OllamaStatus, stats: dict | None, db_error: str | None) -> str:
    llm_level = "ok" if status.has_model(config.LLM_MODEL) else "err"
    if db_error:
        kb_level, kb_text = "err", "Knowledge base unavailable"
    elif stats and stats["n_chunks"]:
        kb_level, kb_text = "ok", f"{stats['n_documents']} docs · {stats['n_chunks']} chunks"
    else:
        kb_level, kb_text = "warn", "Knowledge base empty"
    chips = "".join(
        f'<span class="hero-chip"><span class="dot {level}"></span>{esc(text)}</span>'
        for level, text in (
            ("ok", "100% Local · CPU"),
            (llm_level, config.LLM_DISPLAY_NAME),
            (kb_level, kb_text),
        )
    )
    return (
        f'<div class="hero">{logo_html()}<div>'
        '<div class="hero-eyebrow">Corporate knowledge access</div>'
        '<div class="hero-title">RAG System for INPI</div>'
        '<div class="hero-subtitle">Instituto Nacional da Propriedade Industrial · '
        "grounded answers from internal documents</div>"
        f'<div class="hero-chips">{chips}</div></div></div>'
    )


def render_top_header(status, stats, db_error) -> None:
    with st.container(key="hero"):
        col_brand, col_about = st.columns([9, 1.3], vertical_alignment="center")
        with col_brand:
            st.markdown(hero_html(status, stats, db_error), unsafe_allow_html=True)
        with col_about:
            if st.button("About", use_container_width=True, key="about_button"):
                show_about()


# ----- Sidebar ----- #


def sidebar_header(icon_name: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="sb-head"><div class="sb-head-row">{icon(icon_name, 14)}<span class="sb-title">{esc(title)}</span></div>'
        f'<div class="sb-sub">{esc(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def status_row(label: str, value: str, level: str = "ok") -> str:
    """One status line: dot + plain value when fine, a coloured badge only for warnings and errors."""
    shown = f'<span class="status-badge {level}">{esc(value)}</span>' if level in ("warn", "err") else esc(value)
    return (
        f'<div class="status-row"><span class="k"><span class="dot {level}"></span>{esc(label)}</span>'
        f'<span class="v">{shown}</span></div>'
    )


def render_system_status(status: ollama_manager.OllamaStatus, stats: dict | None, db_error: str | None) -> None:
    rows = []
    if db_error:
        rows.append(status_row("Vector store", "Error", "err"))
    elif stats and stats["n_chunks"]:
        rows.append(status_row("Vector store", f"{stats['n_documents']} docs · {stats['n_chunks']} chunks"))
    else:
        rows.append(status_row("Vector store", "Empty", "warn"))

    if not status.api_available:
        rows.append(status_row("Ollama", "Offline", "err"))
    else:
        rows.append(status_row("Ollama", "Online (localhost)"))
    rows.append(
        status_row(
            "Embedding model",
            "nomic-embed-text" if status.has_model(config.EMBEDDING_MODEL) else "Not available",
            "ok" if status.has_model(config.EMBEDDING_MODEL) else "err",
        )
    )
    rows.append(
        status_row(
            "LLM",
            config.LLM_DISPLAY_NAME if status.has_model(config.LLM_MODEL) else "Not available",
            "ok" if status.has_model(config.LLM_MODEL) else "err",
        )
    )
    origin = reranker.model_origin()
    rows.append(
        status_row(
            "Reranker",
            {"local folder": "MiniLM · local", "Hugging Face cache": "MiniLM · HF cache"}.get(origin, "Not downloaded"),
            {"local folder": "ok", "Hugging Face cache": "warn"}.get(origin, "err"),
        )
    )
    last = format_timestamp(stats["last_indexed_at"]) if stats else "—"
    rows.append(status_row("Last ingestion", last, "na"))
    st.markdown(
        f'<div class="sb-status"><div class="sb-status-title">{icon("cpu", 13)}System status</div>{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )

    if db_error:
        st.caption(f"ChromaDB error: {db_error}")
    if status.missing_models and status.api_available:
        st.caption("Missing models: " + ", ".join(f"`ollama pull {m}`" for m in status.missing_models))
    if not status.api_available and st.button("Retry Ollama", use_container_width=True):
        st.session_state.ollama_autostart_done = False
        get_ollama_status.clear()
        st.rerun()
    if origin == "Hugging Face cache":
        st.caption("Tip: run `python download_rerank.py` to store the reranker in the project folder (offline).")


def render_indexed_documents(collection) -> None:
    with st.expander("Indexed documents", expanded=False):
        documents = vectorstore.list_documents(collection)
        if not documents:
            st.caption("No documents indexed yet.")
            return
        frame = pd.DataFrame(
            [
                {
                    "Document": d.file_name,
                    "Chunks": d.n_chunks,
                    "Type": d.doc_type or "—",
                    "Lang.": d.language or "—",
                    "Version": d.version or "—",
                    "Indexed": format_timestamp(d.indexed_at),
                }
                for d in documents
            ]
        )
        st.dataframe(frame, hide_index=True, use_container_width=True)
        labels = {d.source_file: f"{d.file_name} ({d.n_chunks} chunks)" for d in documents}
        target = st.selectbox("Document to remove", list(labels), format_func=labels.get)
        if st.button("Remove selected document", use_container_width=True):
            removed = vectorstore.delete_document(collection, target)
            clear_results()
            flash(f"Removed {removed} chunks of {labels[target].split(' (')[0]}.")
            st.rerun()
        st.divider()
        confirm = st.checkbox("I want to remove every indexed document")
        if st.button("Clear knowledge base", use_container_width=True, disabled=not confirm):
            vectorstore.clear_collection(get_chroma_client(), embedding_function=get_embedding_function())
            clear_results(include_ingestion=True)
            flash("Knowledge base cleared.")
            st.rerun()


def process_uploads(collection, files, options: dict) -> None:
    reports, previews, errors = [], [], []
    with st.spinner("Processing documents (local embeddings)…"):
        for uploaded in files:
            try:
                result = ingestion.process_pdf(uploaded.getvalue(), uploaded.name, **options)
                report = vectorstore.upsert_document(collection, result, embedder=get_embedding_function())
            except (EmbeddingError, ValueError) as exc:
                errors.append(f"{uploaded.name}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - surface any parser error to the user
                errors.append(f"{uploaded.name}: unexpected error ({exc})")
                continue
            reports.append(f"{result.file_name}: {report.status} ({len(result.chunks)} chunks, {result.strategy})")
            previews.append(
                {
                    "file_name": result.file_name,
                    "strategy": result.strategy,
                    "status": report.status,
                    "identifiers": result.identifiers,
                    "chunks": [
                        {
                            "page": c.metadata["page"],
                            "chars": len(c.page_content),
                            "req_ids": c.metadata["req_ids"],
                            "text": c.page_content,
                        }
                        for c in result.chunks
                    ],
                }
            )
    st.session_state.last_ingestion = previews or st.session_state.last_ingestion
    if errors:
        flash(" · ".join(errors), "error")
    else:
        flash(" · ".join(reports))
    st.rerun()


def active_filters() -> int:
    keys = ("filter_doc_type", "filter_language", "filter_version")
    return sum(st.session_state.get(k, config.FILTER_ALL) != config.FILTER_ALL for k in keys)


def render_sidebar(collection, status, stats, db_error, index_problems: list[str]) -> dict:
    with st.sidebar:
        show_flash()

        # ----- Knowledge base ----- #
        sidebar_header("book", "Knowledge Base", "Documents the assistant can answer from")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type="pdf",
            accept_multiple_files=True,
            help="The PDFs are parsed, chunked and embedded locally.",
        )
        with st.expander("Processing options", expanded=False):
            chunk_size = st.number_input(
                "Chunk size (characters)", min_value=100, max_value=5000, value=config.DEFAULT_CHUNK_SIZE, step=100
            )
            chunk_overlap = st.number_input(
                "Chunk overlap (characters)", min_value=0, max_value=2000, value=config.DEFAULT_CHUNK_OVERLAP, step=50
            )
            preserve_ids = st.toggle(
                "Preserve identifiers (e.g., [REQ001])",
                value=True,
                help="Keeps [REQxxx] / ENTxx identifiers intact and together with their paragraph or list item.",
            )
            doc_type = st.selectbox(
                "Document type",
                config.DOC_TYPES,
                index=config.DOC_TYPES.index(config.DEFAULT_DOC_TYPE),
                key="ingest_doc_type",
            )
            language = st.selectbox("Language", config.LANGUAGES, key="ingest_language")
            version = st.selectbox("Version", config.VERSIONS, key="ingest_version")
        params_valid = chunk_overlap < chunk_size
        if not params_valid:
            st.error("Chunk overlap must be smaller than the chunk size.")

        if st.button("Process Documents", type="primary", use_container_width=True, disabled=not params_valid):
            if not uploaded_files:
                st.warning("Please upload at least one PDF.")
            elif db_error:
                st.error("The vector store is not available.")
            else:
                process_uploads(
                    collection,
                    uploaded_files,
                    {
                        "chunk_size": int(chunk_size),
                        "chunk_overlap": int(chunk_overlap),
                        "preserve_ids": preserve_ids,
                        "doc_type": doc_type,
                        "language": language,
                        "version": version,
                    },
                )

        render_system_status(status, stats, db_error)
        if index_problems:
            st.warning(
                "The knowledge base must be rebuilt: " + "; ".join(index_problems) + ". "
                "Use *Indexed documents → Clear knowledge base* and process the PDFs again."
            )
        if collection is not None:
            render_indexed_documents(collection)

        # ----- Search ----- #
        st.markdown('<div class="sb-spacer"></div>', unsafe_allow_html=True)
        sidebar_header("search", "Search", "Applied to every question")
        n_active = active_filters()
        with st.expander("Metadata filters" + (f" · {n_active} active" if n_active else ""), expanded=False):
            doc_filter = st.selectbox("Document type", [config.FILTER_ALL] + config.DOC_TYPES, key="filter_doc_type")
            lang_filter = st.selectbox("Language", [config.FILTER_ALL] + config.LANGUAGES, key="filter_language")
            version_filter = st.selectbox("Version", [config.FILTER_ALL] + config.VERSIONS, key="filter_version")

        with st.expander("Advanced retrieval options"):
            top_k = st.slider("Retrieved chunks (top-k)", 1, 30, config.EMBEDDING_TOP_K)
            rerank_top_k = st.slider("Chunks sent to the LLM (rerank top-k)", 1, 10, config.RERANK_TOP_K)
            threshold = st.slider(
                "Relevance threshold", 0.0, 1.0, float(config.SIMILARITY_THRESHOLD), 0.05,
                help="Minimum cross-encoder relevance (sigmoid) of the best chunk.",
            )
            use_reranker = st.toggle("Cross-encoder reranking", value=True)
            abstain = st.toggle(
                "Abstain below threshold",
                value=config.DEFAULT_ABSTAIN_BELOW_THRESHOLD,
                disabled=not use_reranker,
                help="If the best chunk is below the threshold, answer 'not found' instead of calling the LLM.",
            )
            cross_lingual_labels = {
                "cosine_fallback": "Cosine fallback",
                "translate": "Translate query (local LLM)",
                "off": "Off (strict cross-encoder)",
            }
            cross_lingual_mode = st.selectbox(
                "Cross-lingual handling",
                list(config.CROSS_LINGUAL_MODES),
                index=config.CROSS_LINGUAL_MODES.index(config.DEFAULT_CROSS_LINGUAL_MODE),
                format_func=cross_lingual_labels.get,
                disabled=not use_reranker,
                help="The cross-encoder is English-only. When the question and the documents are in different "
                "languages, use cosine similarity or translate the query before reranking.",
            )
            cross_lingual_threshold = st.slider(
                "Cross-lingual cosine threshold", 0.0, 1.0, float(config.CROSS_LINGUAL_COSINE_THRESHOLD), 0.05,
                disabled=not use_reranker or cross_lingual_mode != "cosine_fallback",
            )
            if rerank_top_k > top_k:
                st.caption(f"Rerank top-k is capped at top-k ({top_k}).")

    return {
        "settings": RetrievalSettings(
            top_k=top_k,
            rerank_top_k=min(rerank_top_k, top_k),
            similarity_threshold=threshold,
            use_reranker=use_reranker,
            abstain_below_threshold=abstain and use_reranker,
            where=vectorstore.build_where_filter(doc_filter, lang_filter, version_filter),
            cross_lingual_mode=cross_lingual_mode,
            cross_lingual_cosine_threshold=cross_lingual_threshold,
        ),
    }


# ----- Ask tab ----- #

CROSS_LINGUAL_LABELS = {"cosine_fallback": "cosine fallback", "translate": "translated query"}


def active_settings(settings: RetrievalSettings) -> list[str]:
    """Search settings that differ from the defaults (shown under the question box)."""
    chips = []
    n_filters = active_filters()
    if n_filters:
        chips.append(f"Filters: {n_filters} active")
    if settings.top_k != config.EMBEDDING_TOP_K or settings.rerank_top_k != config.RERANK_TOP_K:
        chips.append(f"Top-k: {settings.top_k} → {settings.rerank_top_k}")
    if not settings.use_reranker:
        chips.append("Reranking: off")
        return chips
    if abs(settings.similarity_threshold - config.SIMILARITY_THRESHOLD) > 1e-6:
        chips.append(f"Threshold: {settings.similarity_threshold:.2f}")
    if settings.abstain_below_threshold != config.DEFAULT_ABSTAIN_BELOW_THRESHOLD:
        chips.append("Abstain below threshold: " + ("on" if settings.abstain_below_threshold else "off"))
    if settings.cross_lingual_mode != config.DEFAULT_CROSS_LINGUAL_MODE:
        chips.append(f"Mode: {settings.cross_lingual_mode}")
    if (
        settings.cross_lingual_mode == "cosine_fallback"
        and abs(settings.cross_lingual_cosine_threshold - config.CROSS_LINGUAL_COSINE_THRESHOLD) > 1e-6
    ):
        chips.append(f"Cosine threshold: {settings.cross_lingual_cosine_threshold:.2f}")
    return chips


def render_ask_card(kb_ready: bool, settings: RetrievalSettings) -> tuple[str, bool]:
    with st.container(key="ask_card"):
        st.markdown(
            f'<div class="section-title">{icon("message", 18)}Ask a question</div>'
            '<div class="section-sub">Answers come only from the indexed documents and cite document and page. '
            "Ask in Portuguese or English.</div>",
            unsafe_allow_html=True,
        )
        with st.form("ask_form", border=False):
            col_q, col_btn = st.columns([6, 1])
            with col_q:
                question = st.text_input(
                    "question",
                    key="question_input",
                    placeholder="e.g. Que metodologia de gestão de projeto é imposta pelo requisito [REQ083]?",
                    label_visibility="collapsed",
                )
            with col_btn:
                send = st.form_submit_button("Ask", use_container_width=True)
        if kb_ready:
            st.pills(
                "Try an example",
                list(EXAMPLE_QUESTIONS),
                format_func=EXAMPLE_QUESTIONS.get,
                key="example_pill",
                on_change=use_example,
            )
        chips = active_settings(settings)
        if chips:
            items = "".join(f'<span class="set-chip">{esc(c)}</span>' for c in chips)
            st.markdown(
                f'<div class="settings-row"><span class="lbl">{icon("filter", 13)}Active settings</span>{items}</div>',
                unsafe_allow_html=True,
            )
    return question, send


def render_empty_state(kb_ready: bool) -> None:
    if not kb_ready:
        st.info("The knowledge base is empty: upload PDFs in the sidebar (Knowledge Base) and click *Process Documents*.")
    steps = (
        ("upload", "Index documents", "Upload PDFs in the sidebar: they are chunked, embedded and stored locally."),
        ("message", "Ask in PT or EN", "Type a question or pick an example above. The answer follows your language."),
        ("shield", "Verify the sources", "Each answer cites document and page; the Diagnostics tab shows every retrieval step."),
    )
    items = "".join(
        f'<div class="step"><div class="step-ic">{icon(name, 18)}</div><div><span class="step-n">{n:02d}</span>'
        f"<b>{esc(title)}</b><br>{esc(text)}</div></div>"
        for n, (name, title, text) in enumerate(steps, start=1)
    )
    st.markdown(
        f'<div class="empty-state"><div class="empty-title">How it works</div><div class="steps">{items}</div></div>',
        unsafe_allow_html=True,
    )


def language_pair(meta: dict, sep: str = "→") -> str:
    return f"{(meta.get('query_language') or '?').upper()}{sep}{(meta.get('docs_language') or '?').upper()}"


def answer_header_html(meta: dict) -> str:
    conf = meta["confidence"]
    best = "" if meta["best_score"] is None else f'<span class="num">· {meta["best_score"]:.2f}</span>'
    badges = [f'<span class="badge conf-{level_class(conf)}"><span class="dot"></span>Confidence: {esc(conf)}{best}</span>']
    if meta.get("cross_lingual"):
        strategy = CROSS_LINGUAL_LABELS.get(meta.get("cross_lingual_strategy"), "")
        badges.append(
            f'<span class="badge badge-xl">{icon("globe", 13)}Cross-lingual {esc(language_pair(meta))} · {esc(strategy)}</span>'
        )
    if meta["abstained"]:
        badges.append(f'<span class="badge badge-warn">{icon("ban", 13)}Abstained · low relevance</span>')
    return (
        f'<div class="answer-head"><div class="answer-title"><span class="ic-tile">{icon("spark", 16)}</span>Answer</div>'
        f'<div class="badges">{"".join(badges)}</div></div>'
    )


def answer_notes(meta: dict) -> list[tuple[str, str]]:
    """Generation limits reached by the answer, as (icon, text) pairs shown below it."""
    usage = meta.get("llm_usage") or {}
    notes = []
    completion = usage.get("completion_tokens")
    if completion is not None and config.LLM_NUM_PREDICT is not None and completion >= config.LLM_NUM_PREDICT:
        notes.append(("cut", f"Response stopped at the {config.LLM_NUM_PREDICT}-token safety limit."))
    if usage.get("possibly_truncated"):
        notes.append(
            (
                "alert",
                f"The prompt and the answer reached the model's context window ({usage.get('num_ctx')} tokens): "
                "part of the context may have been dropped.",
            )
        )
    return notes


def answer_foot(meta: dict) -> str:
    if meta["abstained"]:
        return "No passage reached the relevance threshold, so the LLM was not called."
    return "Generated only from the passages below. Verify important information in the cited sources."


def export_markdown(answer: str, sources: list[dict], meta: dict) -> str:
    """The answer as a Markdown report: question, answer, sources (document, page, score), timings and tokens."""
    t = meta["timings"]
    usage = meta.get("llm_usage") or {}
    best = "" if meta["best_score"] is None else f" (best score {meta['best_score']:.2f})"
    lines = [
        "# RAG System for INPI — answer",
        "",
        f"- Date: {format_timestamp(meta.get('answered_at'))}",
        f"- Model: {meta['model']}",
        f"- Confidence: {meta['confidence']}{best}",
    ]
    if meta.get("cross_lingual"):
        strategy = CROSS_LINGUAL_LABELS.get(meta.get("cross_lingual_strategy"), "n/a")
        lines.append(f"- Cross-lingual: {language_pair(meta, ' → ')} · {strategy}")
    if meta["abstained"]:
        lines.append("- Abstained: no passage reached the relevance threshold (the LLM was not called)")
    lines += ["", "## Question", "", meta["question"], "", "## Answer", "", answer.strip(), ""]
    lines += ["## Closest passages" if meta["abstained"] else "## Sources", ""]
    lines += ["| # | Document | Page | Score |", "|---|---|---|---|"]
    for src in sources or []:
        score = "n/a" if src["score"] is None else f"{src['score']:.2f}"
        document = str(src["source_file"]).replace("|", "\\|")
        lines.append(f"| {src['n']} | {document} | {src['page']} | {score} ({src['score_name'].lower()}) |")
    lines += ["", "## Timing and tokens", "", f"- Total: {t['total_s']:.1f} s"]
    lines.append(f"- Retrieval: {t['retrieval_ms']:.0f} ms ({meta['retrieved']} chunks)")
    if t.get("translation_ms"):
        lines.append(f"- Translation: {t['translation_ms']:.0f} ms")
    if meta["reranked"]:
        lines.append(f"- Reranking: {t['rerank_ms']:.0f} ms ({meta['used']} passages to the LLM)")
    else:
        lines.append("- Reranking: off")
    lines.append(f"- Generation: {t['generation_ms'] / 1000:.1f} s")
    if usage.get("prompt_tokens"):
        lines.append(f"- Tokens: {usage['prompt_tokens']} prompt / {usage.get('completion_tokens') or 0} answer")
    lines += [f"- Note: {text}" for _, text in answer_notes(meta)]
    return "\n".join(lines) + "\n"


def export_file_name(meta: dict) -> str:
    try:
        stamp = datetime.fromisoformat(meta.get("answered_at") or "").strftime("%Y%m%d-%H%M")
    except ValueError:
        return "rag-answer.md"
    return f"rag-answer-{stamp}.md"


def render_answer_tail(meta: dict, answer: str, sources: list[dict]) -> None:
    """Notes, actions (copy, export) and the footer line of the answer card."""
    notes = "".join(
        f'<div class="answer-note">{icon(name, 15)}<span>{esc(text)}</span></div>' for name, text in answer_notes(meta)
    )
    if notes:
        st.markdown(notes, unsafe_allow_html=True)
    with st.container(key="answer_actions"):
        with st.popover("Copy"):
            st.caption("The answer in Markdown: use the copy button at the top right of the box.")
            st.code(answer, language="markdown", wrap_lines=True)
        st.download_button(
            "Export .md",
            data=export_markdown(answer, sources, meta),
            file_name=export_file_name(meta),
            mime="text/markdown",
            key="export_answer",
            help="Question, answer, sources (document, page, score), timings and tokens.",
        )
        st.markdown(
            f'<div class="answer-foot">{icon("shield", 13)}<span>{esc(answer_foot(meta))}</span></div>',
            unsafe_allow_html=True,
        )


def without_markdown_images(text: str) -> str:
    """Show Markdown images as text: the browser would otherwise fetch their URL (possibly an external one)."""
    return text.replace("![", "!\\[")


def stream_without_images(chunks):
    """Stream the answer with images neutralised, also when "!" and "[" arrive in different tokens."""
    held = ""
    for chunk in chunks:
        text = held + str(chunk)
        held = "!" if text.endswith("!") else ""
        text = text[:-1] if held else text
        if text:
            yield without_markdown_images(text)
    if held:
        yield held


def answer_body_key(meta: dict) -> str:
    return "answer_body_abstained" if meta["abstained"] else "answer_body"


def render_answer_from_state() -> None:
    meta = st.session_state.metadata
    with st.container(key="answer_card"):
        st.markdown(answer_header_html(meta), unsafe_allow_html=True)
        with st.container(key=answer_body_key(meta)):
            # Markdown only: no raw HTML, and images are shown as text (no automatic requests).
            st.markdown(without_markdown_images(st.session_state.answer))
        render_answer_tail(meta, st.session_state.answer, st.session_state.sources)


def section_head_html(
    title: str, *, number: str | None = None, icon_name: str | None = None, count: int | None = None, note: str = ""
) -> str:
    lead = f'<span class="step-no">{esc(number)}</span>' if number else (icon(icon_name) if icon_name else "")
    badge = "" if count is None else f'<span class="count">{count}</span>'
    extra = f'<span class="muted-note">{esc(note)}</span>' if note else ""
    return f'<div class="section-head">{lead}<span class="title">{esc(title)}</span>{badge}{extra}</div>'


def source_card_html(src: dict) -> str:
    snippet = " ".join(src["snippet"].split())
    snippet = (snippet[:240] + "…") if len(snippet) > 240 else snippet
    tags = "".join(f'<span class="chip">{esc(t)}</span>' for t in src["req_ids"][:5])
    score = src["score"]
    score_text = "n/a" if score is None else f"{score:.2f}"
    width = 0 if score is None else max(0, min(100, round(score * 100)))
    level = level_class(src["label"])
    # One line per card: indented HTML would be rendered as a Markdown code block.
    return (
        '<div class="src-card">'
        f'<div class="src-top"><span class="src-n">{src["n"]}</span>'
        f'<span class="src-doc" title="{esc(src["source_file"])}">{esc(src["source_file"])}</span>'
        f'<span class="chip">p. {esc(src["page"])}</span></div>'
        + (f'<div class="src-tags">{tags}</div>' if tags else "")
        + f'<div class="src-snippet">{esc(snippet)}</div>'
        f'<div><div class="score-label"><span>{esc(src["score_name"])}</span><b>{score_text}</b></div>'
        f'<div class="bar"><div class="fill {level}" style="width:{width}%"></div></div></div>'
        "</div>"
    )


def passage_html(src: dict) -> str:
    """Full text of a passage: escaped, line breaks kept, on a single line of HTML."""
    text = "<br>".join(esc(line) for line in src["snippet"].splitlines())
    return (
        '<div class="passage">'
        f'<div class="passage-head"><span class="src-n">{src["n"]}</span><span>{esc(src["source_file"])}</span>'
        f'<span class="chip">p. {esc(src["page"])}</span></div>'
        f'<div class="passage-text">{text}</div></div>'
    )


def render_sources(sources: list[dict], abstained: bool = False) -> None:
    if not sources:
        return
    title = "Closest passages" if abstained else "Sources"
    note = "not used: below the relevance threshold" if abstained else "passages given to the LLM"
    cards = "".join(source_card_html(s) for s in sources)
    st.markdown(
        section_head_html(title, icon_name="doc", count=len(sources), note=note) + f'<div class="src-grid">{cards}</div>',
        unsafe_allow_html=True,
    )
    label = "View full text of the passage" if len(sources) == 1 else f"View full text of the {len(sources)} passages"
    with st.expander(label):
        st.markdown("".join(passage_html(s) for s in sources), unsafe_allow_html=True)


def render_metrics(meta: dict) -> None:
    t = meta["timings"]
    usage = meta.get("llm_usage") or {}
    first_token = "—" if t["first_token_ms"] is None else f"{t['first_token_ms'] / 1000:.1f} s"
    tokens = (
        f"{usage['prompt_tokens']} / {usage.get('completion_tokens') or 0}" if usage.get("prompt_tokens") else "—"
    )
    rerank = "off" if not meta["reranked"] else f"{t['rerank_ms']:.0f} ms"
    tiles = [
        ("clock", "Total time", f"{t['total_s']:.1f} s", meta["model"]),
        ("search", "Retrieval", f"{t['retrieval_ms']:.0f} ms", f"{meta['retrieved']} chunks"),
        ("layers", "Reranking", rerank, f"→ {meta['used']} passages to the LLM"),
        ("spark", "Generation", f"{t['generation_ms'] / 1000:.1f} s", f"first token {first_token}"),
        ("hash", "Tokens", tokens, "prompt / answer"),
    ]
    if t.get("translation_ms"):
        tiles.insert(2, ("globe", "Translation", f"{t['translation_ms']:.0f} ms", "query translated"))
    cards = "".join(
        f'<div class="metric-card"><div class="metric-label">{icon(name, 14)}{esc(label)}</div>'
        f'<div class="metric-value">{esc(value)}</div><div class="metric-sub">{esc(sub)}</div></div>'
        for name, label, value, sub in tiles
    )
    st.markdown(f'<div class="metric-grid">{cards}</div>', unsafe_allow_html=True)


def history_label(meta: dict) -> str:
    try:
        when = datetime.fromisoformat(meta.get("answered_at") or "").strftime("%H:%M")
    except ValueError:
        when = "—"
    question = " ".join(meta["question"].split())
    question = question if len(question) <= 90 else question[:89] + "…"
    return f"{when} · {meta['confidence']} · {question}"


def render_history() -> None:
    """Previous answers of this session; clicking one shows it again without calling the LLM."""
    history = st.session_state.history
    if not history:
        return
    with st.expander(f"Session history ({len(history)})"):
        st.caption("Each query runs independently — click to revisit a previous answer.")
        with st.container(key="history_list"):
            for entry in history:
                st.button(
                    history_label(entry["metadata"]),
                    key=f"history_{entry['id']}",
                    on_click=restore_entry,
                    args=(entry["id"],),
                    disabled=entry["id"] == st.session_state.current_entry,
                    use_container_width=True,
                )


# ----- Diagnostics tab ----- #


def section_head(title: str, number: str | None = None, icon_name: str | None = None) -> None:
    st.markdown(section_head_html(title, number=number, icon_name=icon_name), unsafe_allow_html=True)


def kv_html(items: list[tuple[str, str]], wide: list[tuple[str, str]] | None = None) -> str:
    """Key/value cards in a 3-column grid; ``wide`` items take a full row."""
    cells = "".join(
        f'<div class="kv{css}"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
        for css, group in (("", items), (" wide", wide or []))
        for k, v in group
    )
    return f'<div class="kv-grid">{cells}</div>'


def render_diagnostics() -> None:
    meta = st.session_state.metadata
    retrieved = st.session_state.retrieved_details
    rerank_rows = st.session_state.rerank_details
    last_ingestion = st.session_state.last_ingestion

    if not (meta or last_ingestion):
        st.info("Ask a question to inspect the vector search and the reranking, or process documents to see their chunks.")
        return

    if meta:
        section_head("Query pipeline", number="01")
        st.markdown(f'<div class="diag-question">Question: <b>{esc(meta["question"])}</b></div>', unsafe_allow_html=True)
        gate = "on" if meta["gate"] else "off"
        langs = language_pair(meta, " → ")
        items = [
            ("Top-k → passages", f"{meta['retrieved']} → {meta['used']}"),
            ("Languages (question → docs)", langs),
            ("Cross-lingual handling", CROSS_LINGUAL_LABELS.get(meta.get("cross_lingual_strategy"), "not needed")),
            ("Relevance gate", f"{gate} · threshold {meta['threshold']:.2f}"),
            ("Best cross-encoder score", "n/a" if meta["best_score"] is None else f"{meta['best_score']:.3f}"),
            ("Best cosine similarity", "n/a" if meta.get("best_cosine") is None else f"{meta['best_cosine']:.3f}"),
        ]
        wide = [("Translated query", meta["translated_query"])] if meta.get("translated_query") else []
        st.markdown(kv_html(items, wide), unsafe_allow_html=True)  # 6 cards = 3 x 2
        if meta.get("cross_lingual_note"):
            st.caption(meta["cross_lingual_note"])

    if retrieved:
        section_head(f"Vector search (top-{len(retrieved)}, cosine distance)", number="02")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rank": r["rank"],
                        "Chunk ID": r["id"],
                        "Distance": r["distance"],
                        "Similarity": r["similarity"],
                        "Sent to LLM": bool(r["used"]),
                    }
                    for r in retrieved
                ]
            ),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Distance": st.column_config.NumberColumn(format="%.3f"),
                "Similarity": st.column_config.NumberColumn(format="%.3f"),
                "Sent to LLM": st.column_config.CheckboxColumn("Sent to LLM"),
            },
        )
        with st.expander("Full text of the retrieved chunks"):
            for item in retrieved:
                st.markdown(
                    f"**{item['rank']}.** `{item['id']}` — distance **{item['distance']:.3f}** "
                    f"(similarity {item['similarity']:.3f})"
                )
                st.text(item["text"])
                st.divider()
    if rerank_rows:
        section_head("Cross-encoder reranking", number="03")
        best = "n/a" if meta["best_score"] is None else f"{meta['best_score']:.3f}"
        st.caption(
            f"score = sigmoid(logit) · best {best} vs threshold {meta['threshold']:.2f} "
            f"(gate {'on' if meta['gate'] else 'off'}) · selected chunks are sent to the LLM."
        )
        st.dataframe(
            pd.DataFrame(rerank_rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Score (sigmoid)": st.column_config.ProgressColumn(
                    "Score (sigmoid)", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "Selected": st.column_config.CheckboxColumn("Selected"),
            },
        )
    if last_ingestion:
        section_head("Chunks generated by the last ingestion", icon_name="layers")
        for doc in last_ingestion:
            ids = ", ".join(doc["identifiers"][:30]) or "none"
            with st.expander(f"{doc['file_name']} — {len(doc['chunks'])} chunks"):
                st.markdown(
                    f"Strategy `{doc['strategy']}` · status `{doc['status']}` · identifiers: {esc(ids)}"
                )
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "#": i,
                                "Page": c["page"],
                                "Chars": c["chars"],
                                "Identifiers": c["req_ids"],
                                "Preview": " ".join(c["text"].split())[:160],
                            }
                            for i, c in enumerate(doc["chunks"])
                        ]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )


# ----- Query handling ----- #


def build_metadata(prepared) -> dict:
    settings = prepared.settings
    return {
        "question": prepared.question,
        "retrieved": len(prepared.retrieved),
        "used": 0 if prepared.abstained else len(prepared.context_chunks),
        "model": config.LLM_DISPLAY_NAME,
        "confidence": prepared.confidence,
        "best_score": prepared.best_score,
        "threshold": settings.similarity_threshold,
        "gate": settings.abstain_below_threshold,
        "reranked": prepared.rerank is not None,
        "abstained": prepared.abstained,
        "timings": prepared.timings.to_dict(),
        "best_cosine": prepared.best_cosine,
        "query_language": prepared.query_language,
        "docs_language": prepared.docs_language,
        "cross_lingual": prepared.cross_lingual,
        "cross_lingual_strategy": prepared.cross_lingual_strategy,
        "translated_query": prepared.translated_query,
        "cross_lingual_note": prepared.cross_lingual_note,
        "llm_usage": dict(prepared.llm_usage),
        "answered_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def store_results(prepared, answer: str) -> None:
    settings = prepared.settings
    scored = {s.chunk.id: s for s in prepared.rerank.scored} if prepared.rerank else {}
    sources = []
    for n, chunk in enumerate(prepared.context_chunks, start=1):
        s = scored.get(chunk.id)
        if s is not None and not prepared.uses_cosine_scores:
            score, label, name = s.score, reranker.confidence_label(s.score, settings.similarity_threshold), "Relevance"
        else:
            score, label, name = chunk.similarity, "N/A", "Cosine similarity"
        sources.append(
            {
                "n": n,
                "source_file": chunk.metadata.get("file_name") or chunk.source_file,
                "page": chunk.page,
                "snippet": chunk.clean_text,
                "req_ids": chunk.req_ids,
                "score": score,
                "label": label,
                "score_name": name,
            }
        )
    used_ids = {c.id for c in prepared.context_chunks} if not prepared.abstained else set()
    st.session_state.answer = answer
    st.session_state.sources = sources
    st.session_state.metadata = build_metadata(prepared)
    st.session_state.retrieved_details = [
        {
            "rank": i,
            "id": c.id,
            "distance": c.distance if c.distance is not None else float("nan"),
            "similarity": c.similarity if c.similarity is not None else float("nan"),
            "used": c.id in used_ids,
            "text": c.clean_text,
        }
        for i, c in enumerate(prepared.retrieved, start=1)
    ]
    st.session_state.rerank_details = (
        [
            {
                "Rank": s.rank,
                "Chunk ID": s.chunk.id,
                "Logit": round(s.logit, 3),
                "Score (sigmoid)": round(s.score, 3),
                "Selected": bool(s.selected),
            }
            for s in prepared.rerank.scored
        ]
        if prepared.rerank
        else None
    )
    remember_result()


def step_html(kind: str, title: str, detail: str, timing: str = "") -> str:
    """One line of the progress panel: ok (check), skip or stop."""
    name = {"ok": "check", "skip": "skip", "stop": "ban"}[kind]
    ms = f' <span class="ms">· {esc(timing)}</span>' if timing else ""
    return f'<div class="pstep {kind}">{icon(name, 15)}<span><b>{esc(title)}</b>: {esc(detail)}{ms}</span></div>'


def progress_steps(prepared) -> list[str]:
    t, settings = prepared.timings, prepared.settings
    steps = [
        step_html(
            "ok", "Retrieval", f"{len(prepared.retrieved)} chunks (top-{settings.top_k}, cosine)", f"{t.retrieval_ms:.0f} ms"
        )
    ]
    if t.translation_ms:
        steps.append(step_html("ok", "Translation", f"“{prepared.translated_query or '—'}”", f"{t.translation_ms:.0f} ms"))
    if prepared.rerank is None:
        steps.append(step_html("skip", "Reranking", "off, the top-k chunks go to the LLM"))
    else:
        how = "cosine order (cross-lingual fallback)" if prepared.cross_lingual_strategy == "cosine_fallback" else "cross-encoder"
        steps.append(
            step_html("ok", "Reranking", f"{how} → {len(prepared.context_chunks)} passages", f"{t.rerank_ms:.0f} ms")
        )
    if prepared.abstained:
        steps.append(step_html("stop", "Relevance gate", "no passage above the threshold, the LLM is not called"))
    return steps


def answer_question(collection, question: str, settings: RetrievalSettings, status) -> bool:
    """Run the pipeline with visible progress and streaming output. Returns True when an answer was rendered."""
    if not status.ready:
        missing = ", ".join(status.missing_models) or "Ollama server"
        st.error(f"The local models are not available ({missing}). Check the System status panel.")
        return False
    progress = st.status("Retrieving and reranking relevant passages…", expanded=True)
    try:
        model = get_reranker_model() if settings.use_reranker else None
        pipeline = RAGPipeline(collection, reranker_model=model, embedder=get_embedding_function())
        prepared = pipeline.prepare(question, settings)
        for step in progress_steps(prepared):
            progress.markdown(step, unsafe_allow_html=True)
        if not prepared.abstained:
            progress.update(label=f"Generating the answer with {config.LLM_DISPLAY_NAME}…")
        meta = build_metadata(prepared)
        with st.container(key="answer_card"):
            st.markdown(answer_header_html(meta), unsafe_allow_html=True)
            with st.container(key=answer_body_key(meta)):
                answer = st.write_stream(stream_without_images(pipeline.stream_answer(prepared)))
            store_results(prepared, answer if isinstance(answer, str) else "".join(map(str, answer)))
            render_answer_tail(st.session_state.metadata, st.session_state.answer, st.session_state.sources)
    except (EmbeddingError, LLMError) as exc:
        progress.update(label="The answer could not be generated", state="error", expanded=False)
        st.error(str(exc))
        return False
    except Exception as exc:  # noqa: BLE001 - keep the UI alive and explain what happened
        progress.update(label="The answer could not be generated", state="error", expanded=False)
        st.error(f"Unexpected error while answering: {exc}")
        return False
    if prepared.timings.generation_ms:
        progress.markdown(
            step_html("ok", "Generation", "answer streamed", f"{prepared.timings.generation_ms / 1000:.1f} s"),
            unsafe_allow_html=True,
        )
    label = "Abstained: no relevant passage" if prepared.abstained else "Answer ready"
    progress.update(label=f"{label} · {prepared.timings.total_s:.1f} s", state="complete", expanded=False)
    return True


# ----- Main ----- #


def main() -> None:
    st.markdown(CUSTOM_CSS + label_icon_css(), unsafe_allow_html=True)
    init_session_state()
    status = ensure_ollama()

    collection, stats, db_error, index_problems = None, None, None, []
    try:
        collection = get_collection()
        stats = vectorstore.get_stats(collection)
        index_problems = vectorstore.index_problems(collection)
    except Exception as exc:  # noqa: BLE001
        db_error = str(exc)
    kb_ready = collection is not None and bool(stats and stats["n_chunks"])

    render_top_header(status, stats, db_error)
    sidebar = render_sidebar(collection, status, stats, db_error, index_problems)

    tab_ask, tab_diagnostics = st.tabs(["Ask", "Diagnostics"])
    with tab_ask:
        question, send = render_ask_card(kb_ready, sidebar["settings"])
        pending = st.session_state.pop("pending_question", None)
        to_ask = question.strip() if send else (pending or "")

        just_answered = False
        if send and not to_ask:
            st.warning("Please type a question.")
        elif to_ask:
            if collection is None:
                st.error("The vector store is not available.")
            else:
                just_answered = answer_question(collection, to_ask, sidebar["settings"], status)

        if st.session_state.answer:
            if not just_answered:
                render_answer_from_state()
            render_sources(st.session_state.sources, abstained=st.session_state.metadata["abstained"])
            render_metrics(st.session_state.metadata)
        elif not just_answered:
            render_empty_state(kb_ready)
        render_history()

    with tab_diagnostics:
        render_diagnostics()

    st.markdown(
        f'<div class="app-footer">{icon("shield", 13)}<span>100% local · CPU-only · {esc(config.LLM_DISPLAY_NAME)} and '
        "nomic-embed-text via Ollama · ChromaDB · ms-marco-MiniLM cross-encoder · no data leaves this machine</span></div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
