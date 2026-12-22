"""The demo's 360 viewer: one wide band across the page, in the house style of Speridlabs' pages.

The viewer is Pannellum 2.5.6 (MIT, loaded from cdnjs) inside its own frame, so that the page's styles never reach it.
The frame shows the panorama at its full size and carries its own overlays: a label that says what is shown (an
example made beforehand, or a panorama made here) with the words it was asked with, a hint, and three square buttons
(zoom in, zoom out, full screen) in place of the viewer's own controls.
"""

from __future__ import annotations

import json
from html import escape
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

PANNELLUM: Final = "https://cdnjs.cloudflare.com/ajax/libs/pannellum/2.5.6/pannellum"
"""Pannellum's files on cdnjs, without their ``.js`` and ``.css`` extensions."""

FONT: Final = "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&display=swap"
"""The labels' face, loaded inside the frame too: the page's fonts do not reach it."""

FIELD_OF_VIEW: Final = 110
"""The horizontal field of view the viewer opens at, in degrees: wide enough to show most of the scene."""

FRAME_STYLE: Final = """
html, body, #v { margin: 0; height: 100%; background: #0a0a0a; overflow: hidden; }
.ov { position: absolute; z-index: 5; pointer-events: none; padding: 6px 10px; background: rgba(0, 0, 0, 0.6);
  color: rgba(255, 255, 255, 0.72); font: 600 12px/1.35 "IBM Plex Mono", ui-monospace, monospace;
  letter-spacing: 0.12em; text-transform: uppercase; max-width: calc(100% - 160px); }
.ov b { color: #fff; margin-right: 10px; }
.tl { top: 12px; left: 12px; } .bl { bottom: 12px; left: 12px; } .br { bottom: 12px; right: 12px; }
.bl:empty { display: none; }
.tools { position: absolute; z-index: 6; top: 12px; right: 12px; display: flex; gap: 6px; }
.tools button { width: 34px; height: 34px; border: 1px solid rgba(255, 255, 255, 0.55); background: rgba(0, 0, 0, 0.45);
  color: #fff; font: 600 15px ui-monospace, monospace; cursor: pointer; border-radius: 0; }
.tools button:hover { background: #fff; color: #000; }
.empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; padding: 24px;
  color: rgba(255, 255, 255, 0.6); font: 400 17px/1.4 Inter, system-ui, sans-serif; text-align: center; }
@media (max-width: 520px) { .ov { font-size: 10px; max-width: calc(100% - 150px); } .br { display: none; }
  .tools button { width: 30px; height: 30px; } }
"""
"""The frame's own styles: the overlays and the square buttons."""

SCRIPT: Final = """
const v = pannellum.viewer('v', SETTINGS);
document.getElementById('zin').onclick = () => v.setHfov(v.getHfov() - 15);
document.getElementById('zout').onclick = () => v.setHfov(v.getHfov() + 15);
document.getElementById('full').onclick = () => v.toggleFullscreen();
"""
"""The frame's script: the viewer, and the three buttons on it."""


def viewer(panorama: Path | None, kind: str = "", asked: str = "", detail: str = "") -> str:
    """Return the viewer of a panorama, or an empty viewer that says what will appear there.

    Args:
        panorama: The panorama's file, served by the page's file route, or None.
        kind: What is shown, for the label: "Example" or "Made here".
        asked: The words the panorama was asked with, shown beside `kind`.
        detail: The settings it was made with, shown at the bottom.

    Returns:
        The HTML of the viewer: a frame whose page holds the viewer and its overlays.
    """
    if panorama is None:
        body = '<div class="empty">Your panorama opens here, in 360°: drag to look around, scroll to zoom.</div>'
        return frame(body, "")
    settings = {
        "type": "equirectangular",
        "panorama": f"/gradio_api/file={panorama}",
        "autoLoad": True,
        "showControls": False,
        "compass": False,
        "hfov": FIELD_OF_VIEW,
        "minHfov": 30,
        "maxHfov": 120,
        "autoRotate": -2,
        "autoRotateInactivityDelay": 4000,
    }
    label = f"<b>{escape(kind)}</b>{escape(asked)}" if kind else escape(asked)
    body = (
        f'<div id="v"></div><div class="ov tl">{label}</div>'
        f'<div class="ov bl">{escape(detail)}</div><div class="ov br">Drag to look around · scroll to zoom</div>'
        '<div class="tools"><button id="zin" title="Zoom in">+</button>'
        '<button id="zout" title="Zoom out">&minus;</button>'
        '<button id="full" title="Full screen">⤢</button></div>'
    )
    return frame(body, SCRIPT.replace("SETTINGS", json.dumps(settings)))


def frame(body: str, script: str) -> str:
    """Return the frame that holds a viewer's page, so that the page's styles never reach the viewer.

    Args:
        body: The HTML of the frame's body.
        script: The script that starts the viewer, or "" for an empty frame.

    Returns:
        The frame's HTML.
    """
    page = (
        f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="{FONT}">'
        f'<link rel="stylesheet" href="{PANNELLUM}.css">'
        f'<script src="{PANNELLUM}.js"></script><style>{FRAME_STYLE}</style></head><body>{body}'
        f"<script>{script}</script></body></html>"
    )
    return (
        f'<div class="iris-frame"><iframe title="Panorama in 360 degrees" srcdoc="{escape(page, quote=True)}" '
        "allowfullscreen></iframe></div>"
    )
