"""PrivacyLens - Streamlit application.

Run it from the project folder with:

    streamlit run app.py

The app follows the workflow of the project:
Input -> Review & redact -> Risk summary -> Export.
All real work is done by the modules in ``src/``; this file only builds the
user interface and handles errors in a friendly way.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import html
import json
import logging
import re
from pathlib import Path

import altair as alt
import pandas as pd
import pymupdf
import streamlit as st

from src.config import ConfigError, load_config, resolve_path, setup_logging
from src.file_processor import InputError, ScannedPdfError, load_input
from src.ner_detector import ModelNotAvailableError, load_ner_model
from src.pipeline import ScanResult, scan
from src.redactor import RedactionError, detection_rectangles, redact, redact_pdf, verify_pdf_redaction
from src.report_generator import LIMITATIONS, build_summary, detections_to_csv, summary_to_json
from src.manual import MAX_LENGTH as MANUAL_MAX_LENGTH
from src.manual import ManualItemError, find_manual_detections
from src.risk_analyzer import normalize_for_counting
from src.risk_analyzer import score as risk_score
from src.schemas import ALL_CATEGORIES, MANUAL_CATEGORIES, LoadResult

logger = logging.getLogger("privacylens.app")

CATEGORY_HELP = {
    "PERSON": "Name of a person (found by the AI model)",
    "ORG": "Company or organisation (AI model)",
    "LOCATION": "City, state or country (AI model)",
    "ADDRESS": "Street address (AI model)",
    "EMAIL": "Email address (rule)",
    "PHONE": "Phone number, incl. Saudi formats (rule)",
    "ID_LIKE": "Number that looks like an ID (rule)",
    "CREDIT_CARD": "Payment card number (rule + checksum)",
    "IBAN": "Bank account number (rule)",
    "OTHER": "Anything else you chose to hide, such as a date (added by you)",
}
# Plain names shown in the interface. The codes (PERSON, ID_LIKE, ...) stay in
# the exported files, where they appear as placeholders such as [REDACTED-PHONE].
CATEGORY_LABELS = {
    "PERSON": "Person",
    "ORG": "Organisation",
    "LOCATION": "Place",
    "ADDRESS": "Address",
    "EMAIL": "Email",
    "PHONE": "Phone number",
    "ID_LIKE": "ID-like number",
    "CREDIT_CARD": "Card number",
    "IBAN": "IBAN",
    "OTHER": "Other",
}
# Every category the interface can show: the scan's own, then "Other", which only
# the user can choose (for an item they add by hand).
UI_CATEGORIES = ALL_CATEGORIES + MANUAL_CATEGORIES
SAMPLE_NAMES = {
    "sample_cv.pdf": "CV (PDF)",
    "sample_email.txt": "Email (text file)",
    "sample_letter.pdf": "Letter (PDF)",
    "sample_multi_page.pdf": "Multi-page report (PDF)",
    "sample_scanned.pdf": "Scanned page (PDF, not supported)",
}
MAX_PREVIEW_CHARACTERS = 30_000
FOUND_BY = {"regex": "Rule", "ner": "AI model", "propagated": "Repeat of a found name", "manual": "You"}
# One way to show confidence in every table. Rules match exact patterns and have
# no confidence, so their cell stays empty instead of showing "None".
CONFIDENCE_COLUMN = st.column_config.ProgressColumn(
    "AI confidence",
    min_value=0,
    max_value=100,
    format="%d%%",  # whole percentages, the same unit as the sidebar setting
    help="How sure the AI model was. Empty for items found by rules (exact patterns) or added by you.",
)


def plural(count: int, word: str, plural_form: str | None = None) -> str:
    """'1 item', '2 items': counts read as words, not 'item(s)'."""
    return f"{count} {word if count == 1 else (plural_form or word + 's')}"


def category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category)


def confidence_percent(confidence: float | None) -> int | None:
    """A model probability (0-1) as a whole percentage, or None for rule matches."""
    return None if confidence is None else round(confidence * 100)


def document_title(file_name: str | None) -> str:
    """The data page's Document field: a sample by the name the sample list gives it."""
    if not file_name:
        return "Pasted text"
    if file_name in SAMPLE_NAMES:
        return f"Sample: {SAMPLE_NAMES[file_name]}"
    return file_name


def document_name(file_name: str | None) -> str:
    """How a scanned document is named in messages: the sample's plain name, the file name, or "your text"."""
    if not file_name:
        return "your text"
    if file_name in SAMPLE_NAMES:
        return f"the sample **{SAMPLE_NAMES[file_name]}**"
    return f"**{file_name}**"


# ------------------------------------------------------------------- look
# "Security Print" (see DESIGN.md). Nine categories share three ink families, so
# colour groups them and the printed name tells them apart; colour is never the
# only cue. These colours are for the interface only; the report figures made by
# src/visualization.py keep their own palette.
INK = {"navy": "#15233f", "teal": "#2e6e70", "rose": "#a8506a", "black": "#111111", "rule": "#c9cdc4"}
FAMILIES = {
    "people": {"name": "People & places", "ink": INK["navy"], "tint": "#dde4f0"},
    "contact": {"name": "Contact details", "ink": INK["teal"], "tint": "#d5e9e6"},
    "numbers": {"name": "Numbers & finance", "ink": INK["rose"], "tint": "#f2dde3"},
    # Not a fourth ink: items the user files under "Other" use the slate label colour.
    "other": {"name": "Other", "ink": "#4d5a72", "tint": "#e6e8e3"},
}
CATEGORY_FAMILY = {
    "PERSON": "people", "ORG": "people", "LOCATION": "people", "ADDRESS": "people",
    "EMAIL": "contact", "PHONE": "contact",
    "ID_LIKE": "numbers", "CREDIT_CARD": "numbers", "IBAN": "numbers",
    "OTHER": "other",
}
# Categories in family order (people, contact, numbers, other), so the category
# picker, the colour key and the lists all read in the same order.
CATEGORIES_BY_FAMILY = sorted(UI_CATEGORIES, key=lambda c: list(FAMILIES).index(CATEGORY_FAMILY[c]))
# Risk levels are one navy value ramp, so they share no hue with the three
# category families; the level is always printed as a word too.
LEVEL_TINTS = {"Low": "#eef0f3", "Medium": "#c9d0dc", "High": "#8a96ac", "Critical": INK["navy"]}
LEVEL_TEXT = {"Critical": "#ffffff"}  # navy text elsewhere (at least 5:1 on every step)

STYLE = """
<style>
/* The one pattern in the app: a fine-line "guilloche" band, as on an identity
   page. Used twice only: the results data page and a passed redaction check. */
.pl-band{height:22px;border-bottom:1px solid #c9cdc4;background:
  repeating-radial-gradient(circle at 18% 170%,transparent 0 6px,rgba(46,110,112,.38) 6px 7px),
  repeating-radial-gradient(circle at 82% -70%,transparent 0 8px,rgba(168,80,106,.30) 8px 9px),#fbfcfa}
.pl-datapage{border:1px solid #c9cdc4;background:#fff;margin:6px 0 18px}
.pl-fields{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr) minmax(0,1fr) minmax(0,1.7fr);gap:12px 24px;padding:14px 18px 16px;margin:0}
.pl-fields div{min-width:0}
@media (max-width:640px){.pl-fields{grid-template-columns:1fr 1fr}.pl-fields div:first-child,.pl-fields div:last-child{grid-column:1 / -1}}
.pl-fields dd,.pl-scale-labels{font-variant-numeric:tabular-nums}
/* Streamlit metrics (the risk score, the insights figures) take the data page's
   value role: 1.5rem/700 with tabular figures, instead of 2.25rem/400. */
[data-testid="stMetricValue"],[data-testid="stMetricValue"] p{font-size:1.5rem;font-weight:700;line-height:1.25;color:#15233f;font-variant-numeric:tabular-nums}
/* Inline code (file and folder names): Streamlit draws it at .75em, which is
   10.5px inside a caption. .9em keeps it a little smaller than its line. */
[data-testid="stMarkdownContainer"] code,[data-testid="stCaptionContainer"] code{font-size:.9em}
::selection{background:rgba(21,35,63,.16);color:#15233f}
/* Type. Captions use the
   slate label ink instead of Streamlit's faded text (about 4:1, below AA): 6.0:1
   on the sidebar, 6.4:1 on the ground. Prose stops at a readable measure. */
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#4d5a72;opacity:1}
/* text-wrap-style only: the text-wrap shorthand would also undo Streamlit's
   nowrap on short labels such as the slider's value. */
[data-testid="stMarkdownContainer"] p,[data-testid="stCaptionContainer"] p,[data-testid="stAlert"] p{max-width:60ch;text-wrap-style:pretty}  /* 60ch of "0" is about 75 letters in Public Sans */
h1,h2,h3{text-wrap-style:balance}
/* Wide layout, capped: tables and the preview get room on a laptop, but on a large
   screen the main column stops at 1200px instead of stretching edge to edge. */
[data-testid="stMainBlockContainer"]{max-width:1200px;margin-left:auto;margin-right:auto}
/* Phones and touch. The result and input tabs fit a 375px screen once their gap
   shrinks, so the last tab never scrolls out of view. On touch
   screens, tabs and buttons get a 44px target. */
@media (max-width:480px){[role="tablist"]{gap:8px}}
/* Phones: less space above the title (also on a phone turned sideways), and the
   honest-limits notice moves below step 1 (see scan_page), so the upload control
   is on the first screen. */
@media (min-width:641px){.st-key-limits_narrow{display:none}}
@media (max-width:640px){.st-key-limits_wide{display:none}}
@media (max-width:640px),(max-height:500px){[data-testid="stMainBlockContainer"]{padding-top:4.25rem}}
/* A preview page has a hairline edge, like the text preview, so white paper does not
   melt into the ground. On wide screens it stops at 800px: the text is then about
   13px, as on a phone with "Larger page" on, and a page no longer fills two screens. */
.st-key-preview_fit [data-testid="stImage"] img,.st-key-preview_zoomed [data-testid="stImage"] img{border:1px solid #c9cdc4}
.st-key-preview_fit [data-testid="stImage"] img{max-width:min(100%,800px)!important}
/* The upload box repeats the size limit its label already gives ("20MB per file"). */
[data-testid="stFileUploaderDropzoneInstructions"]{display:none}
/* The phone-only "Larger page" switch for the PDF preview (see preview_section). */
@media (min-width:641px){.st-key-preview_size{display:none}}
@media (max-width:640px){.st-key-preview_zoomed [data-testid="stImage"]{overflow-x:auto;overscroll-behavior-x:contain}
  .st-key-preview_zoomed [data-testid="stImage"] img{width:800px!important;max-width:none!important}}
@media (pointer:coarse){[role="tab"],[data-testid^="stBaseButton"],a[data-testid="stTopNavLink"],a[data-testid="stSidebarNavLink"],
  [data-testid="stButtonGroup"] button,[data-testid="stExpander"] summary,[data-baseweb="select"]>div,
  [data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"]{min-height:44px}
  [data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapseButton"] button{min-width:44px;min-height:44px}
  [data-testid="stCheckbox"] label{min-height:44px;align-items:center}}
/* Page bar. The two page links look like the result tabs (teal underline on the
   current page) instead of Streamlit's grey pill; slate for the other page is
   6.4:1 on the ground. */
a[data-testid="stTopNavLink"]{background:transparent;border-radius:0;padding:0 2px;margin:0 10px 0 0;border-bottom:2px solid transparent}
a[data-testid="stTopNavLink"] p{color:#4d5a72}
a[data-testid="stTopNavLink"]:hover{background:transparent;border-bottom-color:#c9cdc4}
a[data-testid="stTopNavLink"]:hover p,a[data-testid="stTopNavLink"][aria-current="page"] p{color:#15233f}
a[data-testid="stTopNavLink"][aria-current="page"]{border-bottom-color:#2e6e70}
a[data-testid="stTopNavLink"][aria-current="page"] p{font-weight:600}
.pl-privacy{margin:-.25rem 0 1rem;color:#4d5a72}
/* Read by screen readers and kept when text is copied, but not drawn. */
.pl-sr{position:absolute;width:1px;height:1px;margin:-1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
/* Scoped to the sidebar: Streamlit's sidebar paragraph rule beats a bare class. */
[data-testid="stSidebar"] p.pl-side-heading{font-size:1.25rem;font-weight:700;line-height:1.25;color:#15233f;margin:0 0 .25rem}
.pl-fields dt{font-size:.75rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#4d5a72}
.pl-fields dd{margin:2px 0 0;font-size:1.5rem;font-weight:700;line-height:1.25;overflow-wrap:break-word}
.pl-fields dd.pl-name{font-size:1.05rem;padding-top:.35rem}
.pl-fields dd small{display:block;font-size:.875rem;font-weight:400;color:#4d5a72}
.pl-check{border:1px solid #2e6e70;background:#fff;margin:4px 0 12px}
.pl-check .pl-band{height:20px}
.pl-check p{margin:0;padding:12px 16px;line-height:1.5}
.pl-level{display:inline-block;padding:3px 12px;font-weight:600;border:1px solid #15233f;border-radius:4px}
.pl-scale{display:flex;height:14px;border:1px solid #c9cdc4;margin:14px 0 4px;position:relative}
.pl-scale span{display:block;height:100%}
.pl-scale i{position:absolute;top:-6px;width:3px;height:24px;background:#15233f;outline:2px solid #fff;transform:translateX(-2px)}
.pl-scale-labels{display:flex;font-size:.875rem;color:#4d5a72;margin-bottom:.75rem;padding-top:8px;
  background:repeating-linear-gradient(90deg,#8a96ac 0 1px,transparent 1px 10%) 0 0/calc(100% + 1px) 5px no-repeat}  /* ruler ticks: print mark 7 */
/* Print marks (see DESIGN.md "Print marks"): decoration only, drawn with backgrounds and pseudo-elements. */
/* 1. Watermark rosette: faint rings behind the title, top right. stMain is the
   scrolling box (position:absolute; overflow:auto), so the ring scrolls with the page. */
[data-testid="stMain"]::before{content:"";position:absolute;top:0;right:0;width:620px;height:620px;pointer-events:none;z-index:0;
  background:repeating-radial-gradient(circle at 100% 0,transparent 0 11px,rgba(21,35,63,.07) 11px 12px),
             repeating-radial-gradient(circle at 78% -12%,transparent 0 15px,rgba(168,80,106,.07) 15px 16px);
  -webkit-mask-image:radial-gradient(circle at 100% 0,#000 20%,transparent 68%);
  mask-image:radial-gradient(circle at 100% 0,#000 20%,transparent 68%)}
[data-testid="stMainBlockContainer"]{position:relative;z-index:1}
@media (max-width:640px){[data-testid="stMain"]::before{display:none}}
/* 2. Security thread: rose hatching and a hairline near the sidebar's right edge. It
   sits 10px in, clear of the 10px scrollbar gutter Streamlit keeps on that edge. */
[data-testid="stSidebar"]{background:
  repeating-linear-gradient(135deg,rgba(168,80,106,.45) 0 1px,transparent 1px 5px) calc(100% - 10px) 0/5px 100% no-repeat,
  linear-gradient(#c9cdc4,#c9cdc4) calc(100% - 16px) 0/1px 100% no-repeat,#eceee8}
/* 3. Perforated divider: st.divider() is a plain hr in a markdown container; Streamlit's
   margins stay. Its own "hr:not([size]){height:1px}" rule is outranked, not edited. */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] hr:not([size]),
[data-testid="stMain"] [data-testid="stMarkdownContainer"] hr:not([size]){border:0;height:6px;
  background:radial-gradient(circle,#a9afa5 1.1px,transparent 1.6px) 0 50%/9px 6px repeat-x}
/* 4. Title microprint under each page title. */
[data-testid="stMain"] h1::after{content:"";display:block;width:132px;height:6px;margin-top:12px;
  background:repeating-linear-gradient(90deg,#15233f 0 1px,transparent 1px 3px) 0 0/88px 6px no-repeat,
             repeating-linear-gradient(90deg,#a8506a 0 1px,transparent 1px 3px) 92px 0/40px 6px no-repeat}
/* 5. Ruled section heading (h2 only): a short navy bar on a dotted line. */
[data-testid="stMain"] h2{padding-bottom:12px;
  background:linear-gradient(#15233f,#15233f) 0 100%/44px 2px no-repeat,
             repeating-linear-gradient(90deg,#c9cdc4 0 1px,transparent 1px 4px) 0 calc(100% - .5px)/100% 1px no-repeat}
/* 6. Scan frame: teal viewfinder corners on the upload box (an action, so teal). */
[data-testid="stFileUploaderDropzone"]{position:relative}
[data-testid="stFileUploaderDropzone"]::before{content:"";position:absolute;inset:7px;pointer-events:none;
  --t:linear-gradient(#2e6e70,#2e6e70);
  background:var(--t) 0 0/16px 2px,var(--t) 0 0/2px 16px,var(--t) 100% 0/16px 2px,var(--t) 100% 0/2px 16px,
             var(--t) 0 100%/16px 2px,var(--t) 0 100%/2px 16px,var(--t) 100% 100%/16px 2px,var(--t) 100% 100%/2px 16px;
  background-repeat:no-repeat}
/* 7. Ruler ticks: see .pl-scale-labels above. */
/* 8. Crop marks just outside the paper sheets: the data page, the Check passed box and
   the text preview. The preview has no class: the selector matches the inline style
   highlight_html() writes (max-height:460px; the browser stores it as "max-height: 460px",
   so both spellings match), so it depends on that style. The preview
   scrolls and would clip its own ::before, so the marks go on its markdown container,
   which is exactly the preview's size. */
.pl-datapage,.pl-check,[data-testid="stMarkdownContainer"]:has(> div:is([style*="max-height:460px"],[style*="max-height: 460px"])){position:relative}
.pl-datapage::before,.pl-check::before,[data-testid="stMarkdownContainer"]:has(> div:is([style*="max-height:460px"],[style*="max-height: 460px"]))::before{content:"";position:absolute;inset:-7px;pointer-events:none;
  --c:linear-gradient(#8a96ac,#8a96ac);
  background:var(--c) 0 0/10px 1px,var(--c) 0 0/1px 10px,var(--c) 100% 0/10px 1px,var(--c) 100% 0/1px 10px,
             var(--c) 0 100%/10px 1px,var(--c) 0 100%/1px 10px,var(--c) 100% 100%/10px 1px,var(--c) 100% 100%/1px 10px;
  background-repeat:no-repeat}
</style>
"""


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading the AI model (first time only)...")
def get_model():
    """Load the NER model once per server process."""
    return load_ner_model()


def highlight_html(
    text: str, detections: list, hidden_ids: set[str] | None = None, kept_ids: set[str] | None = None
) -> str:
    """Return the text as HTML with every detection highlighted.

    If ``hidden_ids`` is given, those detections are shown as black
    ``[REDACTED]`` bars instead (redaction preview). Detections in ``kept_ids``
    (unticked: they stay in the file) get a dashed underline instead of a solid one.
    """
    hidden_ids = hidden_ids or set()
    kept_ids = kept_ids or set()
    parts: list[str] = []
    cursor = 0
    for detection in sorted(detections, key=lambda d: d.start):
        if detection.start >= len(text):
            break
        parts.append(html.escape(text[cursor : detection.start]))
        if detection.id in hidden_ids:
            # Removed text is solid black, the same as in the redacted PDF.
            parts.append(
                f'<span style="background:{INK["black"]};color:#fff;padding:1px 8px;'
                f'font-size:0.78em;letter-spacing:.06em">REDACTED-{detection.category}</span>'
            )
        else:
            family = FAMILIES[CATEGORY_FAMILY.get(detection.category, "people")]
            line = "dashed" if detection.id in kept_ids else "solid"
            # The brackets are hidden on screen but read aloud and copied, so the text
            # comes out as "Fatimah Al-Shehri (Person)" instead of "Fatimah Al-ShehriPerson".
            parts.append(
                f'<mark style="background:{family["tint"]};color:{INK["navy"]};border-bottom:2px {line} {family["ink"]};padding:1px 3px" '
                f'title="{CATEGORY_HELP.get(detection.category, detection.category)}">{html.escape(detection.text)}'
                f'<sup style="font-size:0.75rem;font-weight:600;margin-left:3px"><span class="pl-sr"> (</span>'
                f'{category_label(detection.category)}<span class="pl-sr">)</span></sup></mark>'
            )
        cursor = detection.end
    parts.append(html.escape(text[cursor:]))
    return (
        '<div style="white-space:pre-wrap;line-height:2;max-height:460px;overflow-y:auto;background:#fff;'
        f'border:1px solid {INK["rule"]};padding:14px 18px;font-size:1rem">'
        + "".join(parts)
        + "</div>"
    )


def legend_html(categories: list[str]) -> str:
    """The three ink families, each with the categories it covers in this document."""
    items = []
    for key, family in FAMILIES.items():
        members = [category_label(c) for c in categories if CATEGORY_FAMILY.get(c) == key]
        if members:
            items.append(
                # The swatch is drawn like a highlight in the preview, so the key matches what it explains.
                f'<span style="display:inline-block;margin-right:18px"><span aria-hidden="true" style="background:{family["tint"]};'
                f'border-bottom:2px solid {family["ink"]};padding:0 4px;margin-right:6px">Aa</span>'
                f'<b>{family["name"]}:</b> {", ".join(members)}</span>'
            )
    return '<div style="margin:4px 0 10px 0;font-size:0.875rem;line-height:1.9">' + "".join(items) + "</div>"


def render_pdf_page(pdf_bytes: bytes, page_number: int, outline: list | None = None) -> bytes:
    """Render one PDF page as a PNG image, optionally outlining rectangles.

    ``outline`` holds ``(rect, colour, kept)``: kept items (they stay in the file)
    get a dashed outline, removed ones a solid one, so the two differ without colour.
    """
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        page = document[page_number]
        for rect, color, kept in outline or []:
            page.draw_rect(rect, color=color, width=1.2, dashes="[3 2] 0" if kept else None)
        return page.get_pixmap(dpi=150).tobytes("png")


def next_step(message: str) -> None:
    """Close a result tab by pointing to the next one (Streamlit cannot switch tabs for the user)."""
    st.markdown(f"**Next:** {message}")


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))


# -------------------------------------------------------------------- pages
def sidebar(config: dict, show_settings: bool) -> dict:
    """Draw the sidebar and return the scan settings.

    Switching pages happens in the bar across the top (see ``main``); the sidebar
    holds only the app name and, on the scan page, the scan settings.
    """
    with st.sidebar:
        # The app name is the logo above (st.logo in main); the page title is the one h1.
        st.caption("Find and redact sensitive information before you share a document.")

        # The scan settings only affect the scan page, so they only appear there. Their
        # values live in our own session keys, because Streamlit forgets the value of a
        # widget that is not drawn (here: while the insights page is open).
        st.session_state.setdefault("setting_confidence", float(config["ner"]["min_confidence"]))  # 0-1
        st.session_state.setdefault("setting_labels", bool(config["redaction"]["pdf_show_labels"]))
        if show_settings:
            # Give the widgets back their last value when they are drawn again.
            # The slider works in whole percentages, the unit the result tables use.
            st.session_state.setdefault("widget_confidence_percent", round(st.session_state["setting_confidence"] * 100))
            st.session_state.setdefault("widget_labels", st.session_state["setting_labels"])
            st.divider()
            # A styled paragraph, not a heading: the sidebar comes first in the page, and a
            # heading here would sit above the page's own title for screen-reader users.
            st.markdown('<p class="pl-side-heading">Settings</p>', unsafe_allow_html=True)
            st.session_state["setting_confidence"] = st.slider(
                "How sure the AI must be",
                min_value=30,
                max_value=95,
                key="widget_confidence_percent",
                step=5,
                format="%d%%",
                help="Each name, organisation, place and address the AI finds has a confidence between 0% and 100%. "
                "Emails, phone numbers, IDs, cards and IBANs are found by rules and are not affected.",
            ) / 100
            # What each setting does is written out, not hidden in a help icon:
            # touch screens cannot hover, and both settings change the result.
            st.caption("Lower finds more names and places, with more false alarms. Applies when you scan again.")
            st.session_state["setting_labels"] = st.toggle(
                "Show the category on PDF redaction bars",
                key="widget_labels",
            )
            st.caption("When on, each black bar says what kind of information it hides (for example PERSON), "
                       "and whoever receives the file can read that.")
        min_confidence = st.session_state["setting_confidence"]
        show_labels = st.session_state["setting_labels"]

        st.divider()
        # The privacy promise itself is on the scan page, where it is also visible on phones.
        st.caption(f"Version {config['app']['version']} - ARTI 303 final project")
    return {"min_confidence": min_confidence, "show_labels": show_labels}


def input_identity(origin: str, text: str | None = None, file: bytes | None = None, file_name: str | None = None) -> str:
    """A short fingerprint of an input, to tell whether the results on screen belong to it."""
    if origin == "sample":
        return f"sample:{file_name}"
    if origin == "upload":
        return f"upload:{file_name}:{len(file or b'')}"
    return "text:" + hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()


def set_scan_notice(kind: str, message: str) -> None:
    """Remember a message about the last scan; it is shown under the input tabs."""
    st.session_state["scan_notice"] = (kind, message)


def run_scan(
    config: dict,
    settings: dict,
    origin: str,
    text: str | None = None,
    file: bytes | None = None,
    file_name: str | None = None,
) -> None:
    """Load the input, run the scan and store the result in the session."""
    scan_config = copy.deepcopy(config)
    scan_config["ner"]["min_confidence"] = settings["min_confidence"]
    # Forget the previous document, so old results never sit under a new error.
    for key in ("load_result", "scan_result", "selected_ids", "pdf_cache", "scanned_from", "undo", "manual_notice", "scan_notice"):
        st.session_state.pop(key, None)
    if file is None and text is not None and not text.strip():
        set_scan_notice("warning", "Paste some text into the box first, then press **Scan text**.")
        return
    try:
        with st.spinner("Reading and checking the input..."):
            load_result = load_input(text=text, file=file, file_name=file_name, config=scan_config)
        get_model()  # shows its own spinner the first time
        with st.spinner("Looking for sensitive information..."):
            scan_result = scan(load_result, scan_config)
    except ScannedPdfError as error:
        # An expected, documented limitation rather than a fault: say what to do instead.
        set_scan_notice(
            "warning",
            f"{error}\n\nIf you have the original document (for example in Word or Google Docs), save it as a PDF again "
            "and upload that file. If you only have the scan, turn it into text first with a text-recognition (OCR) tool, "
            "or type the parts you need into **Paste text**.",
        )
        return
    except InputError as error:
        set_scan_notice("error", f"**Input problem:** {error}")
        return
    except ModelNotAvailableError as error:
        set_scan_notice("error", f"**AI model problem:** {error}")
        return
    except Exception:  # anything unexpected: tell the user, log the details
        logger.exception("Unexpected failure during scan")
        if file is None:
            set_scan_notice("error", "Something went wrong while scanning this text. Please try again; if it keeps happening, try a shorter part of the text.")
        else:
            set_scan_notice("error", "Something went wrong while processing this file. Please try again, or try another file.")
        return

    st.session_state["load_result"] = load_result
    st.session_state["scan_result"] = scan_result
    st.session_state["scan_confidence"] = settings["min_confidence"]
    st.session_state["scanned_from"] = input_identity(origin, text, file, file_name)
    # Kept so the document can be scanned again after a settings change (see scan_page).
    st.session_state["last_input"] = {"origin": origin, "text": text, "file": file, "file_name": file_name}
    # A new number per scan: the result tabs are keyed by it, so every new scan opens on the first tab.
    st.session_state["scan_number"] = st.session_state.get("scan_number", 0) + 1
    # The results start below the fold, so say that the scan finished and where to look.
    found = len(scan_result.detections)
    set_scan_notice("success", f"Scanned {document_name(file_name)}: {plural(found, 'item')} found. The results are below.")
    # Safe default: everything that was found is selected for redaction.
    st.session_state["selected_ids"] = {detection.id for detection in scan_result.detections}
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1


def stale_results_note(identity: str, button_label: str) -> None:
    """Say so when the results on screen belong to a different input than the one in this tab."""
    scanned = st.session_state.get("scanned_from")
    if scanned is None or scanned == identity or "load_result" not in st.session_state:
        return
    name = st.session_state["load_result"].file_name
    shown = document_name(name) if name else "the text you scanned earlier"
    st.info(f"The results below are for {shown}. Press **{button_label}** to scan this one instead.")


def input_section(config: dict, settings: dict) -> None:
    """Step 1: the three ways to provide a document."""
    st.header("1. Choose what to scan", anchor=False)
    upload_tab, paste_tab, sample_tab = st.tabs(["Upload a file", "Paste text", "Try a sample"])

    with upload_tab:
        limits = config["input"]
        uploaded = st.file_uploader(
            f"PDF (text-based) or TXT, up to {limits['max_file_mb']} MB and {limits['max_pdf_pages']} pages",
        )
        # Said in the open, not in a help icon: touch screens cannot hover.
        st.caption("Scanned PDFs (photos of pages) cannot be read; use a PDF with selectable text, or a TXT file.")
        if uploaded is not None:
            stale_results_note(input_identity("upload", file=uploaded.getvalue(), file_name=uploaded.name), "Scan file")
        # Always enabled, like Scan text: a missing input gets the same kind of message
        # in both tabs, and the results already on screen stay.
        if st.button("Scan file", type="primary"):
            if uploaded is None:
                st.warning("Choose a file above first, then press **Scan file**.")
            else:
                run_scan(config, settings, "upload", file=uploaded.getvalue(), file_name=uploaded.name)
                # Draw the page again, so notes computed before the scan (such as the
                # "results are for another file" note) describe the new results.
                st.rerun()

    with paste_tab:
        # The text lives in our own session key as well as the widget's, because
        # Streamlit forgets the value of a widget that is not drawn (while the
        # insights page is open), and the box would come back empty.
        st.session_state.setdefault("widget_paste", st.session_state.get("saved_paste", ""))
        # A form, so Ctrl+Enter in the box runs the scan (Streamlit's own hint says
        # "Press Ctrl+Enter to submit form").
        with st.form("paste_form", border=False):
            pasted = st.text_area(
                "Paste your text here", height=180, placeholder="Paste an email, a message, a letter...", key="widget_paste"
            )
            if pasted.strip():
                stale_results_note(input_identity("text", text=pasted), "Scan text")
            submitted = st.form_submit_button("Scan text", type="primary")
        if submitted:
            st.session_state["saved_paste"] = pasted
            if not pasted.strip():
                st.warning("Paste some text into the box first, then press **Scan text**.")
            else:
                run_scan(config, settings, "text", text=pasted)
                st.rerun()

    with sample_tab:
        samples_dir = resolve_path("data/samples")
        samples = sorted(path.name for path in samples_dir.glob("*") if path.suffix.lower() in (".pdf", ".txt"))
        if not samples:
            st.info("No sample files found. Create them with: `python scripts/03_make_synthetic_docs.py`")
        else:
            choice = st.selectbox(
                "Fictional sample documents (generated, no real data)",
                samples,
                format_func=lambda name: SAMPLE_NAMES.get(name, name),
            )
            st.caption("The scanned page is an image-only PDF: use it to see how unsupported files are handled.")
            stale_results_note(input_identity("sample", file_name=choice), "Scan sample")
            if st.button("Scan sample", type="primary"):
                run_scan(config, settings, "sample", file=(samples_dir / choice).read_bytes(), file_name=choice)
                st.rerun()

    # Shown under the tabs, not inside one, so a problem stays visible when the user
    # switches tabs. Errors stay until the next scan; the success line shows once.
    # Always one container, even when empty: a message that appears and disappears
    # must not shift the result tabs below it, or Streamlit resets them to the first tab.
    notice_slot = st.container()
    notice = st.session_state.get("scan_notice")
    if notice:
        kind, message = notice
        {"success": notice_slot.success, "warning": notice_slot.warning, "error": notice_slot.error}[kind](message)
        if kind == "success":
            st.session_state.pop("scan_notice")


def score_scale_html(score_value: int, bands: list[dict]) -> str:
    """The 0-100 scale split into the configured risk bands, with a mark at the score."""
    segments, labels, start = [], [], 0
    for band in bands:
        width = band["max"] - start
        segments.append(f'<span style="width:{width}%;background:{LEVEL_TINTS.get(band["level"], "#fff")}"></span>')
        labels.append(f'<span style="width:{width}%">{band["level"]}</span>')
        start = band["max"]
    marker = f'<i style="left:{min(max(score_value, 0), 100)}%" title="Score {score_value}"></i>'
    return (
        f'<div class="pl-scale" role="img" aria-label="Score {score_value} of 100">{"".join(segments)}{marker}</div>'
        f'<div class="pl-scale-labels" aria-hidden="true">{"".join(labels)}</div>'
    )


def points_chart(risk) -> alt.Chart:
    """Horizontal bars of the points each category adds, coloured by ink family and labelled with the value."""
    rows = pd.DataFrame(
        {
            "Category": category_label(category),
            "Points": details["points"],
            "Family": FAMILIES[CATEGORY_FAMILY.get(category, "people")]["name"],
        }
        for category, details in risk.breakdown.items()
    )
    present = [family for family in FAMILIES.values() if family["name"] in set(rows["Family"])]
    order = rows.sort_values("Points", ascending=False)["Category"].tolist()
    base = alt.Chart(rows).encode(
        y=alt.Y("Category:N", sort=order, title=None),
        x=alt.X("Points:Q", title="Points (before the total cap of 100)", axis=alt.Axis(tickCount=5)),
    )
    bars = base.mark_bar(height=18).encode(
        color=alt.Color(
            "Family:N",
            scale=alt.Scale(domain=[f["name"] for f in present], range=[f["ink"] for f in present]),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
        tooltip=["Category", alt.Tooltip("Points:Q", format="~g"), "Family"],
    )
    values = base.mark_text(align="left", dx=4, color=INK["navy"], fontSize=14, fontWeight=600).encode(text=alt.Text("Points:Q", format="~g"))
    return (
        (bars + values)
        .properties(height=36 * len(rows) + 40)
        # Chart text is on the caption step (14px) in the app's face, like the scale labels.
        .configure(font="Public Sans, sans-serif")
        .configure_axis(labelFontSize=14, titleFontSize=14, labelColor=INK["navy"], titleColor=INK["navy"], grid=False)
        .configure_legend(labelFontSize=14, labelColor=INK["navy"])
        .configure_view(stroke=None)
    )


def risk_tab(result: ScanResult, config: dict) -> None:
    risk = result.risk
    left, right = st.columns([1, 2])
    with left:
        st.metric("Privacy risk score", f"{risk.score} / 100")
        st.markdown(
            f'<span class="pl-level" style="background:{LEVEL_TINTS.get(risk.level, "#fff")};'
            f'color:{LEVEL_TEXT.get(risk.level, INK["navy"])}">{risk.level} risk</span>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(score_scale_html(risk.score, config["risk"]["bands"]), unsafe_allow_html=True)
        if risk.breakdown:
            st.markdown(
                "The score measures how much personal information this document contains, "
                "not whether anything is wrong with it. CVs, letters and forms normally score high. "
                "In **Review & redact**, hide what the recipient does not need."
            )

    if not risk.breakdown:
        st.info("Nothing was detected, so the score is 0.")
        return

    st.subheader("Points by category", anchor=False)
    st.altair_chart(points_chart(risk), width="stretch")

    st.subheader("How the score was calculated", anchor=False)
    breakdown = pd.DataFrame(
        {
            "Category": category_label(category),
            "Times found": details["detections"],
            "Unique items": details["unique_items"],
            "Base points": details["base_points"],
            "Points": details["points"],
            "Capped": "yes, at 2x base" if details["capped"] else "",
        }
        for category, details in risk.breakdown.items()
    )
    # Close the arithmetic: the sum of the rows, and the cap that turns it into the score.
    raw_total = round(sum(details["points"] for details in risk.breakdown.values()), 2)
    total_cap = config["risk"]["total_cap"]
    total_row = {
        "Category": "Total",
        "Times found": int(breakdown["Times found"].sum()),
        "Unique items": int(breakdown["Unique items"].sum()),
        "Base points": None,
        "Points": raw_total,
        "Capped": f"yes, at {total_cap}: score {risk.score}" if raw_total > total_cap else f"score {risk.score}",
    }
    breakdown = pd.concat([breakdown, pd.DataFrame([total_row])], ignore_index=True)
    # The total row has no base points: shown as an empty cell, not "None".
    breakdown["Base points"] = breakdown["Base points"].map(lambda v: "" if pd.isna(v) else f"{v:g}")
    st.dataframe(
        breakdown,
        hide_index=True,
        width="stretch",
        # "Capped" is medium width so the total row's "yes, at 100: score 100" is not cut off.
        column_config={
            "Base points": st.column_config.TextColumn(alignment="right"),
            "Capped": st.column_config.TextColumn(width="medium"),
        },
    )
    st.caption(
        "Rule: the first unique item of a category gives its base points; each additional unique item adds 25% "
        "of the base; a category gives at most 2x its base; the total is capped at 100. "
        "This score is defined by this project. It is not an official privacy standard."
    )
    next_step("Open **Review & redact** to choose what to remove, or **Export** when you are done.")


def current_redacted_pdf(load_result: LoadResult, result: ScanResult, selected: set[str], show_labels: bool) -> bytes:
    """Build the redacted PDF only when the selection changed (it is cached)."""
    key = (tuple(sorted(selected)), show_labels, id(result))
    cache = st.session_state.get("pdf_cache")
    if cache is None or cache["key"] != key:
        pdf_bytes = redact_pdf(load_result, result.detections, selected, show_labels=show_labels)
        check = verify_pdf_redaction(pdf_bytes, load_result, result.detections, selected)
        cache = {"key": key, "bytes": pdf_bytes, "check": check}
        st.session_state["pdf_cache"] = cache
    return cache["bytes"]


def group_detections(detections: list) -> list[list]:
    """Group the detections that are the same item (same category and same text, ignoring case and spacing).

    The review table shows one row per group, so unticking a repeated name keeps
    every copy of it instead of leaving the other copies hidden.
    """
    groups: dict[tuple[str, str], list] = {}
    for detection in sorted(detections, key=lambda d: d.start):
        key = (detection.category, normalize_for_counting(detection.category, detection.text))
        groups.setdefault(key, []).append(detection)
    return list(groups.values())


def change_selection(new_selection: set[str], description: str) -> None:
    """Apply a bulk change to the ticks and remember the old ticks so it can be undone."""
    old_selection = set(st.session_state["selected_ids"])
    if new_selection == old_selection:
        return
    st.session_state["undo"] = {"selection": old_selection, "description": description}
    st.session_state["selected_ids"] = new_selection
    st.session_state["editor_version"] += 1  # rebuild the table with the new ticks


def markdown_text(text: str) -> str:
    """Escape document text so st.markdown shows it as written (no bold, links or lists)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~])", r"\\\1", text)


def remove_manual_items(result: ScanResult, group: list, config: dict) -> None:
    """Take back an item the user added by hand (every place it was found)."""
    ids = {d.id for d in group}
    detections = [d for d in result.detections if d.id not in ids]
    st.session_state["scan_result"] = dataclasses.replace(result, detections=detections, risk=risk_score(detections, config))
    st.session_state["selected_ids"] = set(st.session_state["selected_ids"]) - ids
    st.session_state["editor_version"] += 1
    st.session_state.pop("undo", None)  # the old ticks would refer to the removed item
    st.session_state["manual_notice"] = (
        f'Removed "{group[0].text}" ({category_label(group[0].category)}). It is no longer hidden.'
    )
    st.rerun()


def manual_add_form(load_result: LoadResult, result: ScanResult, config: dict) -> None:
    """Let the user hide text that the rules and the AI model did not find."""
    notice = st.session_state.pop("manual_notice", None)
    if notice:
        st.success(notice)
    with st.expander("Did the scan miss something? Hide it here", expanded=not result.detections):
        with st.form("manual_add", clear_on_submit=True, border=False):
            text_column, category_column = st.columns([3, 2])
            query = text_column.text_input(
                "Text to hide", placeholder="For example 23 October 2026", max_chars=MANUAL_MAX_LENGTH
            )
            category = category_column.selectbox(
                "What kind of information is it?",
                CATEGORIES_BY_FAMILY,
                index=None,
                format_func=category_label,
                placeholder="Choose a category",
                help="Used for the placeholder in the exported text, for example [REDACTED-PHONE], and for the risk score.",
            )
            submitted = st.form_submit_button("Hide this text too")
        st.caption(
            "Every place this text appears in the document is hidden, ignoring upper and lower case. "
            "Choose **Other** for anything that fits no category, such as a date: it is hidden as "
            "[REDACTED-OTHER] and does not change the risk score."
        )
        added_by_you = group_detections([d for d in result.detections if d.source == "manual"])
        if added_by_you:
            st.markdown("**Added by you**")
            for group in added_by_you:
                label = category_label(group[0].category)
                times = f", {len(group)} times" if len(group) > 1 else ""
                text_column, button_column = st.columns([3, 1], vertical_alignment="center")
                text_column.markdown(f"{markdown_text(group[0].text)} ({label}{times})")
                if button_column.button("Remove", key=f"remove_{group[0].id}", width="stretch"):
                    remove_manual_items(result, group, config)
    if not submitted:
        return
    if category is None:
        st.warning("Choose what kind of information it is, then press **Hide this text too** again.")
        return
    try:
        added = find_manual_detections(load_result.canonical_text, query, category, result.detections)
    except ManualItemError as error:
        st.warning(str(error))
        return
    detections = sorted(result.detections + added, key=lambda d: d.start)
    st.session_state["scan_result"] = dataclasses.replace(result, detections=detections, risk=risk_score(detections, config))
    st.session_state["selected_ids"] = set(st.session_state["selected_ids"]) | {d.id for d in added}
    st.session_state["editor_version"] += 1
    st.session_state.pop("undo", None)
    st.session_state["manual_notice"] = (
        f'Added "{added[0].text}" ({category_label(category)}), found {plural(len(added), 'time')}. It is ticked for removal.'
    )
    st.rerun()


def categories_explained(result: ScanResult) -> None:
    """What each category found in this document means, and the rule or label behind each item."""
    present = [category for category in CATEGORIES_BY_FAMILY if any(d.category == category for d in result.detections)]
    with st.expander("What the categories mean"):
        for category in present:
            st.markdown(f"- **{category_label(category)}**: {CATEGORY_HELP[category]}")
    with st.expander("Technical details: rule names and character positions"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Category": category_label(d.category),
                    "Text": d.text,
                    "Found by": FOUND_BY.get(d.source, d.source),
                    "AI confidence": confidence_percent(d.confidence),
                    "Rule / label": d.raw_label,
                    "Start": d.start,
                    "End": d.end,
                }
                for d in result.detections
            ),
            hide_index=True,
            width="stretch",
            column_config={"AI confidence": CONFIDENCE_COLUMN},
        )


def bulk_ticks(result: ScanResult) -> None:
    """Change many ticks at once, with Undo in the same row as the buttons it reverses."""
    present = [category for category in CATEGORIES_BY_FAMILY if any(d.category == category for d in result.detections)]
    # Folded away: most people change a few single ticks, and the table should be the
    # first thing under the instructions. The key keeps it open across reruns once the
    # user has opened it, so the Undo message inside stays in view.
    with st.expander("Change many ticks at once", key="bulk_ticks"):
        # Two short rows instead of one crowded one, so no button label gets cut off.
        # Undo sits in the same row as the bulk buttons it reverses; the row is a
        # horizontal container, so the three buttons stay on one line on a phone too.
        category_column, apply_column = st.columns([3, 1], vertical_alignment="bottom")
        button_row = st.container(horizontal=True)
        if button_row.button("Select all"):
            change_selection({d.id for d in result.detections}, "You ticked every item.")
        if button_row.button("Clear all"):
            change_selection(set(), "You unticked every item.")
        chosen_categories = category_column.multiselect(
            "Remove only these categories (unticks all the others)", present, format_func=category_label,
            placeholder="For example Person, Phone number",
        )
        if apply_column.button("Apply", width="stretch", disabled=not chosen_categories):
            names = ", ".join(category_label(c) for c in chosen_categories)
            change_selection(
                {d.id for d in result.detections if d.category in chosen_categories},
                f"You ticked only these categories: {names}.",
            )

        # Drawn after the three bulk buttons are handled, so it is enabled in the same run as the change.
        undo = st.session_state.get("undo")
        if button_row.button("Undo", icon=":material/undo:", disabled=not undo):
            st.session_state.pop("undo")
            st.session_state["selected_ids"] = undo["selection"]
            st.session_state["editor_version"] += 1
            st.session_state["undo_notice"] = "Undone: the ticks are back as they were before."
            st.rerun()
        undo_notice = st.session_state.pop("undo_notice", None)
        if undo:
            st.caption(f"{undo['description']} Press **Undo** to put the ticks back as they were.")
        elif undo_notice:
            st.caption(undo_notice)


def review_table(result: ScanResult) -> set[str]:
    """One row per distinct item with its tick; returns the ids ticked for removal."""
    selected = st.session_state["selected_ids"]
    groups = group_detections(result.detections)
    table = pd.DataFrame(
        {
            "Remove": all(d.id in selected for d in group),
            "Category": category_label(group[0].category),
            "Text": group[0].text,
            "Times found": len(group),
            "Found by": ", ".join(dict.fromkeys(FOUND_BY.get(d.source, d.source) for d in group)),
            "AI confidence": confidence_percent(max((d.confidence for d in group if d.confidence is not None), default=None)),
            "Group": number,
        }
        for number, group in enumerate(groups)
    )
    edited = st.data_editor(
        table,
        hide_index=True,
        width="stretch",
        # Tall enough for every row up to 20, so no item hides behind the table's own
        # scroll bar (Streamlit's default shows about 10 rows); 35px per row plus the header.
        height=35 * (min(len(table), 20) + 1) + 3,
        disabled=["Category", "Text", "Times found", "Found by", "AI confidence", "Group"],
        column_config={
            "AI confidence": CONFIDENCE_COLUMN,
            "Remove": st.column_config.CheckboxColumn(help="Ticked: removed from the exported files, every time it appears"),
            "Group": None,  # internal: links a row back to its detections
        },
        key=f"editor_{st.session_state['editor_version']}",
    )
    selected = {d.id for number in edited.loc[edited["Remove"], "Group"] for d in groups[int(number)]}
    st.session_state["selected_ids"] = selected
    st.caption(f"{len(selected)} of {plural(len(result.detections), 'found item')} ticked for removal.")
    return selected


def label_text(text: str) -> str:
    """Document text for a widget label, which Streamlit renders as markdown.

    The label is also the checkbox's accessible name, read out as written, so only
    the characters that would change the formatting are escaped (backslashes there
    are rare), and an invisible word joiner after "@" and "://" stops email
    addresses and links from turning into clickable links inside the label.
    """
    escaped = re.sub(r"([\\`*_~\[\]<>$|])", r"\\\1", text)
    joiner = chr(0x2060)  # WORD JOINER: invisible, not read aloud
    return escaped.replace("@", "@" + joiner).replace("://", ":/" + joiner + "/").replace("www.", "www" + joiner + ".")


def toggle_group(ids: set[str]) -> None:
    """Tick or untick one item (every place it appears) from the list view; keeps the table in step."""
    selected = set(st.session_state["selected_ids"])
    st.session_state["selected_ids"] = selected - ids if ids <= selected else selected | ids
    st.session_state["editor_version"] += 1  # rebuild the table with the new ticks


def tick_list(result: ScanResult) -> None:
    """The same ticks as the table, as ordinary checkboxes.

    The table is drawn on a canvas: a screen reader hears each tick as "true" or
    "false", and it is awkward with a keyboard. Real checkboxes have a name and a
    state. Each key stays the same for the whole scan, so keyboard focus stays on a
    checkbox after Space; its value is set from the shared selection before it is
    drawn, so a change made in the table shows here too.
    """
    selected = st.session_state["selected_ids"]
    scan_number = st.session_state.get("scan_number", 0)
    with st.expander("Tick items in a list instead (easier with a keyboard or screen reader)"):
        for group in group_detections(result.detections):
            ids = {d.id for d in group}
            key = f"tick_{scan_number}_{group[0].id}"
            st.session_state[key] = ids <= selected
            times = f", found {len(group)} times" if len(group) > 1 else ""
            st.checkbox(
                f"Remove {label_text(group[0].text)} ({category_label(group[0].category)}{times})",
                key=key,
                on_change=toggle_group,
                args=(ids,),
            )


def page_description(load_result: LoadResult, result: ScanResult, selected: set[str], page_number: int, redacted: bool) -> str:
    """A text version of a preview page: what was found on it, what is removed and what stays.

    Used as the image's alt text and as its caption, so the check does not depend on seeing the image.
    """
    page_count = load_result.stats["pages"]
    items = [
        d for d in result.detections
        if any(rect_page == page_number for rect_page, _ in detection_rectangles(load_result.char_boxes, d.start, d.end))
    ]
    where = f"{'Redacted' if redacted else 'Original'}, page {page_number + 1} of {page_count}"
    if not items:
        return f"{where}: nothing was found on this page."
    kept = [d for d in items if d.id not in selected]
    removed = len(items) - len(kept)
    if redacted:
        sentence = f"{where}: {plural(removed, 'found item')} covered by black bars"
    else:
        sentence = f"{where}: {plural(len(items), 'found item')} outlined; a solid outline is removed, a dashed one stays in the file"
    if not kept:
        return sentence + "."
    names = "; ".join(f"{d.text} ({category_label(d.category)})" for d in kept[:MAX_KEPT_LISTED])
    more = f"; and {len(kept) - MAX_KEPT_LISTED} more" if len(kept) > MAX_KEPT_LISTED else ""
    return f"{sentence}. Stays visible: {names}{more}."


def preview_section(load_result: LoadResult, result: ScanResult, selected: set[str], settings: dict) -> None:
    """The document as it will be exported, or as it was with every found item marked."""
    st.subheader("Preview", anchor=False)
    original_label = "Original (found items outlined)" if load_result.source_type == "pdf" else "Original (found items highlighted)"
    view_column, page_column = st.columns([3, 1], vertical_alignment="bottom")
    view = view_column.segmented_control(
        "Show", ["Redacted", original_label], default="Redacted", key="preview_view"
    ) or "Redacted"
    # The colour key, only where the colours show: a redacted PDF page is black bars only,
    # while text previews keep unticked items highlighted.
    if result.detections and (view != "Redacted" or load_result.source_type != "pdf"):
        present = [category for category in CATEGORIES_BY_FAMILY if any(d.category == category for d in result.detections)]
        st.markdown(legend_html(present), unsafe_allow_html=True)

    if load_result.source_type == "pdf":
        try:
            redacted_pdf = current_redacted_pdf(load_result, result, selected, settings["show_labels"])
        except RedactionError as error:
            st.error(f"**Redaction problem:** {error}")
            return
        page_count = load_result.stats["pages"]
        # One page at a time at a readable size: the preview is where the user does
        # the final check, so it gets the full width instead of two small halves.
        page_number = (
            page_column.number_input(f"Page (of {page_count})", min_value=1, max_value=page_count, value=1, step=1) - 1
            if page_count > 1
            else 0
        )
        description = page_description(load_result, result, selected, page_number, redacted=view == "Redacted")
        if view == "Redacted":
            image = render_pdf_page(redacted_pdf, page_number)
        else:
            outline = [
                (rect, hex_to_rgb(FAMILIES[CATEGORY_FAMILY.get(d.category, "people")]["ink"]), d.id not in selected)
                for d in result.detections
                for rect_page, rect in detection_rectangles(load_result.char_boxes, d.start, d.end)
                if rect_page == page_number
            ]
            image = render_pdf_page(load_result.pdf_bytes, page_number, outline)
        # On a phone a whole page is about 340px wide and its text about 6px high. This
        # switch, shown on phones only (CSS), draws the page 800px wide in a box that
        # scrolls sideways, so the text is about 13px and can be read before export.
        with st.container(key="preview_size"):
            zoomed = st.toggle("Larger page (scroll sideways to read)", key="preview_zoom")
        # The description is the alt text and the caption, so the page can be checked without
        # seeing it. The caption sits outside the image so it stays put when the page scrolls.
        with st.container(key="preview_zoomed" if zoomed else "preview_fit"):
            st.image(image, alt=description, width="stretch")
        st.caption(description)
    else:
        text = load_result.canonical_text
        if view == "Redacted":
            preview = highlight_html(text[:MAX_PREVIEW_CHARACTERS], result.detections, hidden_ids=selected)
        else:
            kept = {d.id for d in result.detections} - selected
            preview = highlight_html(text[:MAX_PREVIEW_CHARACTERS], result.detections, kept_ids=kept)
            st.caption("A solid underline is removed from the exported files; a dashed one stays in them.")
        st.markdown(preview, unsafe_allow_html=True)
        if len(text) > MAX_PREVIEW_CHARACTERS:
            st.caption(
                f"The preview shows the first {MAX_PREVIEW_CHARACTERS:,} of {len(text):,} characters. "
                "The table above lists every item, and the exported files cover the whole text."
            )


def review_tab(load_result: LoadResult, result: ScanResult, settings: dict, config: dict) -> None:
    """What was found, what to remove, and a preview of the result, read top to bottom."""
    if not result.detections:
        st.success("No sensitive information was found in this document. If you see something that should be hidden, add it below.")
        manual_add_form(load_result, result, config)
        preview_section(load_result, result, set(), settings)
        return

    st.markdown(
        "Everything found starts ticked for removal. Click a box in the **Remove** column to keep that item "
        "in the file instead; every place it appears follows the same tick."
    )
    bulk_ticks(result)
    selected = review_table(result)
    tick_list(result)
    categories_explained(result)
    manual_add_form(load_result, result, config)
    preview_section(load_result, result, selected, settings)
    next_step("When the preview looks right, open **Export** to download the file.")


MAX_KEPT_LISTED = 15


def residual_score_sentence(remaining, original) -> str:
    """The risk score of the exported file, compared with the original document's."""
    if remaining.score == original.score:
        return f"Risk score of this file: {remaining.score} / 100 ({remaining.level}), the same as the original."
    return (
        f"Risk score of this file: {remaining.score} / 100 ({remaining.level}), "
        f"down from {original.score} ({original.level})."
    )


def export_summary(result: ScanResult, selected: set[str], config: dict, say_score: bool) -> None:
    """Say plainly what the exported files will and will not contain.

    ``say_score`` is False for PDFs: there the remaining risk score is printed in the
    Check passed box, next to the file it describes (see export_tab).
    """
    total = len(result.detections)
    if total == 0:
        st.markdown("Nothing was found, so the exported files are the same as the original text.")
    else:
        kept = [d for d in result.detections if d.id not in selected]
        st.markdown(f"**{total - len(kept)} of {total}** found {'item' if total == 1 else 'items'} will be removed from the exported files.")
        if not kept:
            st.markdown("**Stays in the file:** none of the found items.")
        else:
            # The same text can be found several times; list it once with a count.
            counts: dict[tuple[str, str], int] = {}
            for detection in kept:
                key = (detection.text, category_label(detection.category))
                counts[key] = counts.get(key, 0) + 1
            items = [
                f"{text} ({label}{f', {count} times' if count > 1 else ''})"
                for (text, label), count in list(counts.items())[:MAX_KEPT_LISTED]
            ]
            more = len(counts) - MAX_KEPT_LISTED
            if more > 0:
                items.append(f"and {more} more")
            st.markdown("**Stays in the file (not ticked):** " + "; ".join(items))

        if say_score:
            st.markdown(residual_score_sentence(risk_score(kept, config), result.risk))
    st.info(
        "PrivacyLens removes only what it found. Read the exported file before you send it, "
        "and hide anything it missed yourself."
    )


def export_tab(load_result: LoadResult, result: ScanResult, settings: dict, config: dict) -> None:
    selected: set[str] = st.session_state["selected_ids"]
    base_name = Path(load_result.file_name).stem if load_result.file_name else "pasted_text"

    is_pdf = load_result.source_type == "pdf"
    sanitized = redact(load_result.canonical_text, result.detections, selected, config["redaction"]["placeholder"])
    text_download = (sanitized.encode("utf-8"), f"{base_name}_sanitized.txt", "text/plain")
    # One column, read top to bottom: the file to send first, the check before its
    # button, then the secondary files. Narrower than the page so labels never truncate.
    main_column, _ = st.columns([3, 2])

    with main_column:
        export_summary(result, selected, config, say_score=not is_pdf)
        if load_result.source_type == "pdf":
            st.subheader("Redacted PDF", anchor=False)
            try:
                redacted_pdf = current_redacted_pdf(load_result, result, selected, settings["show_labels"])
                check = st.session_state["pdf_cache"]["check"]
                if check["passed"]:
                    st.markdown(
                        '<div class="pl-check" role="status"><div class="pl-band"></div>'
                        "<p><b>Check passed:</b> the text of "
                        + ("the item" if check["checked"] == 1 else f"all {check['checked']} items")
                        + " you ticked is gone from this PDF. "
                        + html.escape(residual_score_sentence(risk_score([d for d in result.detections if d.id not in selected], config), result.risk))
                        + "</p></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.error(
                        f"Check failed: the text of {plural(len(check['failed_ids']), 'ticked item')} is still in this PDF. "
                        "Do not share this file."
                    )
                st.download_button(
                    "Download redacted PDF",
                    redacted_pdf,
                    f"{base_name}_redacted.pdf",
                    "application/pdf",
                    type="primary" if check["passed"] else "secondary",
                    icon=":material/download:",
                    width="stretch",
                )
                st.caption("The text is deleted from the PDF, not just covered. Document metadata is cleared too.")
            except RedactionError as error:
                st.error(f"**Redaction problem:** {error}")

            st.subheader("Also available", anchor=False)
            st.download_button("Download as plain text (.txt)", *text_download, icon=":material/description:", width="stretch")
            st.caption("The text only, with placeholders such as [REDACTED-PHONE]. The PDF's layout is not kept.")
        else:
            st.subheader("Sanitized text", anchor=False)
            st.download_button(
                "Download sanitized text (.txt)", *text_download, type="primary", icon=":material/download:", width="stretch"
            )
            st.caption("Plain text with placeholders such as [REDACTED-PHONE].")

        with st.expander("Scan report (optional)"):
            st.markdown(
                "A record of the scan: counts, categories, positions and score. "
                "By default the sensitive text itself is left out."
            )
            include_text = st.checkbox("Include the detected text (not recommended)", value=False)
            summary = build_summary(
                load_result, result.detections, result.risk, selected, result.notes, result.model_name, include_sensitive_text=include_text
            )
            st.download_button("Download summary (.json)", summary_to_json(summary), f"{base_name}_summary.json", "application/json", width="stretch")
            st.download_button("Download list of found items (.csv)", detections_to_csv(summary), f"{base_name}_detections.csv", "text/csv", width="stretch")


def measured_coverage_sentence(config: dict) -> str:
    """One sentence with the share of sensitive text the full pipeline missed in the project's own tests."""
    results = read_json(resolve_path(config["evaluation"]["metrics_dir"]) / "evaluation_results.json")
    try:
        synthetic = results["synthetic_documents"]
        covered = float(synthetic["full_pipeline_on_test"]["character_recall"]["overall"])
        documents = int(synthetic["test_documents"])
    except (TypeError, KeyError, ValueError):
        return ""
    if covered > 0.99:
        return f" In our tests on {documents} fictional documents, it hid more than 99% of the sensitive text."
    return f" In our tests on {documents} fictional documents, it hid about {covered:.0%} of the sensitive text."


def items_found_html(detections: list) -> str:
    """The data page count, saying how many of the items the user added by hand."""
    added = sum(1 for d in detections if d.source == "manual")
    if not added:
        return str(len(detections))
    return f"{len(detections)}<small>({added} added by you)</small>"


def limits_notice(config: dict) -> None:
    # A calm notice rather than warning yellow: it is on screen all the time, and a
    # permanent alarm stops being read. The same point comes back where it matters,
    # next to the downloads on the Export tab.
    st.info(
        "PrivacyLens uses rules and an AI model. Both can miss items or raise false alarms. "
        "It does **not** guarantee that a document is safe to share: always review the result yourself."
        + measured_coverage_sentence(config),
        icon=":material/info:",
    )


def scan_page(config: dict, settings: dict) -> None:
    st.title("PrivacyLens", anchor=False)
    st.markdown(
        "Find the names, contact details, ID numbers and bank details in a document, choose what to hide, "
        "and download a copy with them removed."
    )
    # The privacy promise sits here rather than in the sidebar, which phones hide.
    st.markdown(
        '<p class="pl-privacy"><b>Private by design:</b> your document is processed on this computer, in memory only. '
        "Nothing is uploaded or saved, and refreshing or closing this page erases it.</p>",
        unsafe_allow_html=True,
    )
    # The honest-limits notice is drawn twice and CSS shows one: above step 1 on wider
    # screens, below it on phones, so a 375px phone shows a way to add a document on
    # its first screen. Each copy sits where it is shown, so reading order matches.
    with st.container(key="limits_wide"):
        limits_notice(config)
    input_section(config, settings)
    with st.container(key="limits_narrow"):
        limits_notice(config)

    if "scan_result" not in st.session_state:
        return
    load_result: LoadResult = st.session_state["load_result"]
    result: ScanResult = st.session_state["scan_result"]

    st.divider()
    st.header("2. Results", anchor=False)
    settings_slot = st.container()  # always present, so the tabs below keep their place (see input_section)
    if st.session_state.get("scan_confidence", settings["min_confidence"]) != settings["min_confidence"]:
        with settings_slot:
            st.info(
                f"You changed **How sure the AI must be** to {settings['min_confidence']:.0%}. These results use "
                f"{st.session_state['scan_confidence']:.0%}. Scanning again starts the review over: your ticks "
                "and the items you added are reset."
            )
            last_input = st.session_state.get("last_input")
            if last_input and st.button("Scan again with the new setting", icon=":material/refresh:"):
                run_scan(config, settings, **last_input)
                st.rerun()
    # The document's "data page": four facts, said once each. The score's details
    # live in the Risk summary tab.
    is_pdf = load_result.source_type == "pdf"
    fields = [
        ("Document", html.escape(document_title(load_result.file_name)), "pl-name"),
        ("Items found", items_found_html(result.detections), ""),
        ("Pages" if is_pdf else "Words", f'{load_result.stats.get("pages", load_result.stats["words"]):,}', ""),
        ("Privacy risk", f"{result.risk.level} ({result.risk.score})", ""),
    ]
    st.markdown(
        '<div class="pl-datapage"><div class="pl-band"></div><dl class="pl-fields">'
        + "".join(f'<div><dt>{label}</dt><dd class="{css}">{value}</dd></div>' for label, value, css in fields)
        + "</dl></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "The risk score counts how much personal information the document holds, not whether anything is wrong "
        "with it: CVs, letters and forms usually score High or Critical. **Risk summary** shows how it was worked out."
    )

    for warning in load_result.warnings:
        st.warning(warning)
    with st.expander("Processing details"):
        # The same facts as before, as a readable list instead of a raw dictionary.
        labels = {
            "characters": "Characters", "words": "Words", "pages": "Pages",
            "pages_without_text": "Pages without text", "images": "Images", "encoding": "Text encoding",
        }
        lines = [
            f"- **{labels.get(key, key.replace('_', ' ').capitalize())}:** "
            + (f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value))
            for key, value in load_result.stats.items()
        ]
        lines += [f"- **AI model:** {result.model_name}", f"- **Time taken:** {result.seconds:.1f} seconds"]
        st.markdown("\n".join(lines))
        if result.notes:
            st.markdown("**Notes from the scan**\n\n" + "\n".join(f"- {note}" for note in result.notes))

    # Keyed per scan: a new scan opens on the first tab instead of the one last used,
    # and within a scan the open tab survives notices appearing above it.
    # Three tabs: what was found and what to remove (one place, so the same items are
    # not listed twice), how the score was worked out, and the files to download.
    tabs = st.tabs(
        ["Review & redact", "Risk summary", "Export"],
        default="Review & redact",
        key=f"result_tabs_{st.session_state.get('scan_number', 0)}",
    )
    with tabs[0]:
        review_tab(load_result, result, settings, config)
    with tabs[1]:
        risk_tab(result, config)
    with tabs[2]:
        export_tab(load_result, result, settings, config)

    with st.expander("Limitations"):
        for limitation in LIMITATIONS:
            st.write(f"- {limitation}")


def read_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


# Scores keep three decimals, like the metrics above them, so the columns line up
# ("0.815" and "0.979", not "0.815" and "0.9792").
SCORE_COLUMNS = {name: st.column_config.NumberColumn(format="%.3f") for name in ("Precision", "Recall", "F1")}
SCORE_COLUMNS["Items in the answer key"] = st.column_config.NumberColumn(format="localized")  # 2,936
HISTORY_COLUMNS = {
    "epoch": st.column_config.NumberColumn("Epoch"),
    "train_loss": st.column_config.NumberColumn("Training loss", format="%.4f"),
    "validation_loss": st.column_config.NumberColumn("Validation loss", format="%.4f"),
    "validation_precision": st.column_config.NumberColumn("Precision", format="%.3f"),
    "validation_recall": st.column_config.NumberColumn("Recall", format="%.3f"),
    "validation_f1": st.column_config.NumberColumn("F1", format="%.3f"),
    "elapsed_minutes": st.column_config.NumberColumn("Minutes so far", format="%.1f"),
}


def scores_table(per_category: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Category": category_label(category),
            "Precision": scores["precision"],
            "Recall": scores["recall"],
            "F1": scores["f1"],
            "Items in the answer key": scores["support"],
        }
        for category, scores in per_category.items()
        if scores["support"] > 0
    )


def insights_page(config: dict) -> None:
    """Show how the model was built: dataset, training and evaluation."""
    st.title("Model & data insights", anchor=False)
    st.caption("Where the AI model comes from and how well it works. All numbers are produced by the scripts in `scripts/`.")
    metrics_dir = resolve_path(config["evaluation"]["metrics_dir"])
    figures_dir = resolve_path(config["data"]["figures_dir"])

    def figure(name: str, caption: str) -> None:
        # One figure per row, at the full column width: side by side they were too
        # small to read on a projector. The caption doubles as the alt text.
        path = figures_dir / name
        if path.exists():
            st.image(str(path), caption=caption, alt=f"Chart: {caption}", width="stretch")

    data_tab, training_tab, evaluation_tab = st.tabs(["Dataset", "Training", "Evaluation"])

    with data_tab:
        summary = read_json(metrics_dir / "data_summary.json")
        if summary is None:
            st.info("No dataset summary yet. Run `python scripts/01_prepare_data.py`.")
        else:
            dataset, stats = summary["dataset"], summary["exploration"]
            st.markdown(f"**Dataset:** [{dataset['name']}]({dataset['url']}) - license **{dataset['license']}** - fully synthetic (no real personal data)")
            first, second, third, fourth = st.columns(4)
            first.metric("Documents after cleaning", f"{stats['documents']:,}")
            second.metric("Label types in dataset", stats["raw_label_types"])
            third.metric("Domains", stats["domains"])
            fourth.metric("Median length (chars)", f"{stats['text_length']['50%']:.0f}")
            st.header("Documents used by this project", anchor=False)
            st.dataframe(
                pd.DataFrame(
                    {"Split": name, "Documents": split["documents"], **{category_label(c): n for c, n in split["entities"].items()}}
                    for name, split in summary["splits"].items()
                ),
                hide_index=True,
                width="stretch",
            )
            figure("01_dataset_label_distribution.png", "Labels in the dataset; blue ones are learned by our model")
            figure("02_category_distribution.png", "PrivacyLens categories after label mapping")
            figure("03_text_length_distribution.png", "Document length")
            figure("04_documents_per_domain.png", "Documents per domain")
            figure("05_spans_per_document.png", "Annotations per document")
            with st.expander("Validation and cleaning report"):
                st.json({"validation": summary["validation"], "cleaning": summary["cleaning"]})
            with st.expander("Dataset limitations"):
                for limitation in summary["limitations"]:
                    st.write(f"- {limitation}")

    with training_tab:
        info = read_json(metrics_dir / "training_history.json")
        if info is None:
            st.info("No training record yet. Run `python scripts/02_train_model.py`.")
        else:
            st.markdown(
                f"The pretrained model **{info['base_model']}** was fine-tuned on **{info['train_documents']:,}** documents "
                f"({info['train_windows']:,} token windows) for **{len(info['history'])} epochs** on *{info['device']}* "
                f"in **{info['training_minutes']} minutes**."
            )
            figure("06_training_history.png", "Training history")
            st.dataframe(pd.DataFrame(info["history"]), hide_index=True, width="stretch", column_config=HISTORY_COLUMNS)
            with st.expander("Hyperparameters and library versions"):
                st.json({"hyperparameters": info["hyperparameters"], "versions": info["versions"], "labels": info["labels"]})

    with evaluation_tab:
        results = read_json(metrics_dir / "evaluation_results.json")
        if results is None:
            st.info("No evaluation results yet. Run `python scripts/04_evaluate.py`.")
        else:
            public, synthetic = results["public_test_set"], results["synthetic_documents"]
            st.header(f"A. Public test set ({public['documents']:,} unseen documents)", anchor=False)
            first, second, third = st.columns(3)
            first.metric("Fine-tuned model F1", f"{public['fine_tuned_model']['overall']['f1']:.3f}")
            second.metric(
                "Baseline model F1",
                f"{public['baseline_model']['overall']['f1']:.3f}",
                help=f"{public['baseline_model']['name']}, scored on people, organisations and places only",
            )
            third.metric("Sensitive characters covered", f"{public['fine_tuned_model']['character_recall']['overall']:.1%}")
            st.markdown(
                "**How to read these numbers.** *Precision* is how often a found item really is sensitive. "
                "*Recall* is how much of the sensitive information is found. *F1* combines the two; 1.0 would be perfect. "
                "*Sensitive characters covered* is the share of sensitive text that ends up hidden."
            )
            st.dataframe(scores_table(public["fine_tuned_model"]["per_category"]), hide_index=True, width="stretch", column_config=SCORE_COLUMNS)
            figure("07_test_scores_by_category.png", "Fine-tuned model per category")
            figure("08_model_comparison.png", "Does fine-tuning help? Comparison with an off-the-shelf model")
            figure("11_regex_scores.png", "Rules (regular expressions) on the dataset's own email, phone and card labels")

            st.header(f"B. Held-out synthetic documents ({synthetic['test_documents']} fictional letters, CVs, forms)", anchor=False)
            pipeline = synthetic["full_pipeline_on_test"]
            first, second, third = st.columns(3)
            first.metric("Complete pipeline F1", f"{pipeline['overall']['f1']:.3f}")
            second.metric("Precision / Recall", f"{pipeline['overall']['precision']:.2f} / {pipeline['overall']['recall']:.2f}")
            third.metric("Sensitive characters covered", f"{pipeline['character_recall']['overall']:.1%}")
            st.dataframe(scores_table(pipeline["per_category"]), hide_index=True, width="stretch", column_config=SCORE_COLUMNS)
            figure("10_synthetic_test_scores.png", "Complete pipeline per category")
            figure("09_threshold_study.png", "Confidence threshold study on the development set")

            errors_path = metrics_dir / "error_analysis_synthetic_test.csv"
            if errors_path.exists():
                st.header("Error analysis (synthetic test documents)", anchor=False)
                errors = pd.read_csv(errors_path)
                st.dataframe(errors, hide_index=True, width="stretch", height=280)
            st.caption(
                "The scores are strict: a found item counts only if its category and both its start and end match the "
                "hand-labelled answer key exactly. 'Sensitive characters covered' is the share of the answer key's "
                "sensitive characters that end up hidden, whatever category hides them."
            )


LOGO_DIR = Path(__file__).resolve().parent / "static" / "logo"
LOGO = LOGO_DIR / "privacylens-logo.svg"   # lens mark + wordmark
LOGO_MARK = LOGO_DIR / "privacylens-mark.svg"  # the lens mark alone


def main() -> None:
    st.set_page_config(page_title="PrivacyLens", page_icon=str(LOGO_MARK), layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    # The full logo sits at the top of the sidebar; with the sidebar closed (and on
    # phones) the lens mark alone sits in the top bar. See DESIGN.md, Logo.
    st.logo(str(LOGO), size="large", icon_image=str(LOGO_MARK))
    try:
        config = load_config()
    except ConfigError as error:
        st.error(f"**Configuration problem:** {error}")
        st.stop()
    if "logging_ready" not in st.session_state:
        setup_logging(config)
        st.session_state["logging_ready"] = True

    # The two pages are switched in a bar across the top. Each has its own address
    # (/ and /insights), so the browser's back button works and the insights page
    # can be linked directly. Session state (settings, the last scan) is shared by
    # both pages, so switching away and back keeps the results.
    def scan() -> None:
        scan_page(config, sidebar(config, show_settings=True))

    def insights() -> None:
        sidebar(config, show_settings=False)
        insights_page(config)

    navigation = st.navigation(
        [
            st.Page(scan, title="Scan a document", default=True),
            st.Page(insights, title="Model & data insights", url_path="insights"),
        ],
        position="top",
    )
    navigation.run()


main()
