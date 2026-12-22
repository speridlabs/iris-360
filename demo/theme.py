"""The demo's look: the house style of Speridlabs' Spaces (Idol, Iris-Z) as a Gradio theme, a stylesheet and a header.

Pure ink on white, or white on black (the page opens dark; the header's button switches and remembers the choice),
one grey ramp, hairline rules, square corners, no shadows, and one accent for what is live: the hovered button, the
picked example. Labels are set in a monospaced face, uppercase and spaced; the title is large and tight. Fonts come
from Google Fonts; nothing licensed ships with the Space.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Final

import gradio as gr

BLACK: Final = "#000000"
"""``--sl-black``."""
WHITE: Final = "#FFFFFF"
"""``--sl-white``."""
INK: Final = "#0A0A0A"
"""``--sl-ink``: running copy."""
GREY: Final = {50: "#F7F7F7", 200: "#DDDDDD", 300: "#BEBEBE", 500: "#6B6B6B", 700: "#2E2E2E", 900: "#0A0A0A"}
"""``--sl-grey-*``: the one grey ramp."""
SIGNAL: Final = "#D94A1F"
"""``--sl-signal``: errors only."""
RULE_DARK: Final = "rgba(255, 255, 255, 0.15)"
"""``--rule`` on dark grounds."""
FIELD_DARK: Final = "rgba(255, 255, 255, 0.25)"
CSS: Final = Path(__file__).with_name("style.css")
"""The layout, the header and the labels, which the theme variables do not reach."""

SCRIPT: Final = """() => {
  const set = (dark) => {
    document.body.classList.toggle('dark', dark);
    localStorage.setItem('sl-theme', dark ? 'dark' : 'light');
  };
  set(localStorage.getItem('sl-theme') !== 'light');
  document.addEventListener('click', (event) => {
    if (event.target.closest('#sl-theme')) set(!document.body.classList.contains('dark'));
  });
}"""
"""Runs once when the page loads: dark by default; the header's button flips Gradio's ``dark`` class and remembers."""


def theme() -> gr.themes.Base:
    """Return the Gradio theme of the demo: the one of Speridlabs' other Spaces."""
    font = [gr.themes.GoogleFont("Inter", weights=(400, 500, 600, 700)), "ui-sans-serif", "system-ui", "sans-serif"]
    mono = [gr.themes.GoogleFont("IBM Plex Mono", weights=(400, 500, 600, 700)), "ui-monospace", "monospace"]
    base = gr.themes.Base(
        font=font, font_mono=mono, radius_size=gr.themes.sizes.radius_none, text_size=gr.themes.sizes.text_lg
    )
    return base.set(
        body_background_fill=WHITE,
        body_background_fill_dark=BLACK,
        body_text_color=BLACK,
        body_text_color_dark=WHITE,
        block_background_fill=WHITE,
        block_background_fill_dark=BLACK,
        background_fill_primary=WHITE,
        background_fill_primary_dark=BLACK,
        background_fill_secondary=GREY[50],
        background_fill_secondary_dark="#111111",
        border_color_primary="#E3E3E3",
        border_color_primary_dark=RULE_DARK,
        block_border_color="#E3E3E3",
        block_border_color_dark=RULE_DARK,
        block_shadow="none",
        input_background_fill=WHITE,
        input_background_fill_dark=BLACK,
        input_border_color="#D4D4D4",
        input_border_color_dark=FIELD_DARK,
        input_border_color_focus=BLACK,
        input_border_color_focus_dark=WHITE,
        button_primary_background_fill=BLACK,
        button_primary_background_fill_dark=WHITE,
        button_primary_background_fill_hover=SIGNAL,
        button_primary_background_fill_hover_dark=SIGNAL,
        button_primary_text_color=WHITE,
        button_primary_text_color_dark=BLACK,
        color_accent=SIGNAL,
        color_accent_soft="#FBE7E0",
        slider_color=SIGNAL,
        slider_color_dark=SIGNAL,
        checkbox_background_color_selected=BLACK,
        checkbox_background_color_selected_dark=WHITE,
    )


def header(name: str, tagline: str, links: dict[str, str]) -> str:
    """Return the page header: the title, its links and the tagline.

    A label sits above the title, the link buttons and the light and dark switch beside it.

    Args:
        name: The title.
        tagline: One or two sentences under the title; it may hold ``<strong>`` and ``<em>``.
        links: Button text to address, in the order shown; the first is drawn filled.

    Returns:
        The header's HTML.
    """
    kinds = ["sl-primary"] + ["sl-link"] * (len(links) - 1)
    buttons = "".join(
        f'<a class="{kind}" href="{escape(address, quote=True)}" target="_blank" rel="noopener">{escape(text)}</a>'
        for kind, (text, address) in zip(kinds, links.items(), strict=False)
    )
    switch = '<button id="sl-theme" type="button" aria-label="Switch light and dark"></button>'
    return (
        '<div class="sl-head"><span class="sl-label">Speridlabs · Research</span>'
        f'<div class="sl-row"><h1>{escape(name)}</h1><div class="sl-links">{buttons}{switch}</div></div>'
        f"<p>{tagline}</p></div>"
    )
