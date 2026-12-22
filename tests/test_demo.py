"""The demo opens on `fast`, runs on a local card without ZeroGPU, and its viewer and examples hold.

The app itself is read, not imported: Gradio is an optional dependency. Its viewer and its examples need nothing
but the standard library, so they are imported by path (the demo is a folder of scripts, not a package).
"""

from __future__ import annotations

import ast
import html
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from iris360.names import VARIANTS

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
APP = (DEMO / "app.py").read_text()
REQUEST = ["variant", "prompt", "photographs", "seed", "randomize", "enhance", "steps", "no_people", "with_photographs"]
"""The arguments of one request, in the order Gradio passes them."""


def load(name: str) -> ModuleType:
    """Import one of the demo's standard-library modules by its path."""
    spec = importlib.util.spec_from_file_location(f"demo_{name}", DEMO / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def function(name: str) -> ast.FunctionDef:
    """Return a function of the app, wherever it is defined."""
    for node in ast.walk(ast.parse(APP)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    msg = f"demo/app.py has no {name}"
    raise AssertionError(msg)


def budget_keys() -> list[str]:
    """Return the variants of the demo's BUDGET, in order."""
    for node in ast.walk(ast.parse(APP)):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "BUDGET":
            assert isinstance(node.value, ast.Dict)
            return [str(key.value) for key in node.value.keys if isinstance(key, ast.Constant)]
    msg = "demo/app.py has no BUDGET"
    raise AssertionError(msg)


def test_the_demo_opens_on_fast_and_never_offers_base() -> None:
    """The demo opens on `fast`, the quickest variant for a shared GPU, and never offers base."""
    keys = budget_keys()
    assert keys[0] == "fast"
    assert set(keys) <= set(VARIANTS)
    assert "base" not in keys


def test_the_demo_carries_no_internal_note() -> None:
    """The demo carries no internal note."""
    assert not re.search(r"TODO|RELEASE[:]|PLAN\.md|private Space|not measured", APP, flags=re.IGNORECASE)


def test_zerogpu_is_imported_only_on_a_zerogpu_space() -> None:
    """`spaces` is imported under the ZeroGPU switch alone: installed on a local card, it must change nothing."""
    tree = ast.parse(APP)
    guarded = [
        inner
        for node in tree.body
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "ON_ZEROGPU"
        for inner in ast.walk(node)
        if isinstance(inner, ast.Import) and any(alias.name == "spaces" for alias in inner.names)
    ]
    everywhere = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        and ("spaces" in {alias.name for alias in node.names} or getattr(node, "module", None) == "spaces")
    ]
    assert len(guarded) == 1
    assert everywhere == guarded
    assert 'os.environ.get("SPACES_ZERO_GPU"' in APP


def test_the_local_demo_does_not_install_zerogpu() -> None:
    """The `demo` extra installs Gradio alone: the Space adds `spaces` itself."""
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert not [requirement for requirement in extras["demo"] if requirement.startswith("spaces")]


def test_the_composer_hands_a_request_its_arguments_in_order() -> None:
    """Gradio passes the inputs by position: the composer, `generate` and `duration` agree on the order."""
    assert [argument.arg for argument in function("generate").args.args] == REQUEST
    assert [argument.arg for argument in function("duration").args.args] == REQUEST
    returned = next(node for node in ast.walk(function("inputs")) if isinstance(node, ast.Return))
    assert isinstance(returned.value, ast.List)
    assert [element.attr for element in returned.value.elts if isinstance(element, ast.Attribute)] == REQUEST


def test_the_viewer_opens_wide_on_the_panorama_and_escapes_what_was_asked() -> None:
    """The viewer loads the panorama from the page's file route at 110 degrees; the prompt is text, never markup."""
    shown = load("viewer").viewer(Path("/out/p.png"), "Example", 'a "red" <door>', "dev · seed 3 · 3K · 360°")
    assert shown.startswith('<div class="iris-frame"><iframe')
    page = html.unescape(shown)
    assert '"panorama": "/gradio_api/file=/out/p.png"' in page
    assert '"hfov": 110' in page
    assert "<b>Example</b>a &quot;red&quot; &lt;door&gt;" in page
    assert "dev · seed 3 · 3K · 360°" in page
    assert "<door>" not in page


def test_an_empty_viewer_says_what_will_appear() -> None:
    """Without a panorama the viewer starts nothing and says what will open there."""
    page = html.unescape(load("viewer").viewer(None))
    assert "Your panorama opens here" in page
    assert "pannellum.viewer(" not in page


def test_the_examples_open_on_the_candy_world_and_run_on_the_offered_variants() -> None:
    """The examples run on the variants the demo offers, each with a panorama made beforehand; the first is candy."""
    examples = load("gallery").read_examples(DEMO / "examples" / "presets.json", budget_keys())
    assert examples[0].prompt == "a world made of candy"
    assert {example.variant for example in examples} <= set(budget_keys())
    assert all(example.panorama and example.panorama.endswith(".jpg") for example in examples)
    assert len({example.panorama for example in examples}) == len(examples)


def test_an_example_the_demo_cannot_run_is_refused(tmp_path: Path) -> None:
    """An example that names a variant the demo does not offer, or a photograph that is missing, is refused."""
    gallery = load("gallery")
    presets = tmp_path / "presets.json"
    presets.write_text(json.dumps([{"prompt": "a room", "variant": "base", "seed": 1}]))
    with pytest.raises(RuntimeError, match="base"):
        gallery.read_examples(presets, ["fast", "dev"])
    presets.write_text(json.dumps([{"prompt": "a room", "variant": "fast", "seed": 1, "images": ["missing.jpg"]}]))
    with pytest.raises(RuntimeError, match=r"missing\.jpg"):
        gallery.read_examples(presets, ["fast", "dev"])


def test_an_example_without_its_panorama_has_no_picture() -> None:
    """A copy of the code without the panoramas shows no example picture instead of failing."""
    example = load("gallery").Example("a room", (), "fast", 1, "not-shipped.jpg")
    assert example.made() is None
    assert example.thumbnail() is None


def test_a_card_that_holds_every_variant_never_loads_again() -> None:
    """With every variant in memory a request finds its pipeline there."""

    def refuse(variant: str) -> str:
        raise AssertionError(variant)

    pipelines = load("pipelines").Pipelines({"fast": "fast", "dev": "dev"}, refuse)
    assert [pipelines.get(name) for name in ("dev", "fast", "dev")] == ["dev", "fast", "dev"]


def test_a_card_that_holds_one_variant_swaps_it_on_request() -> None:
    """A card that holds one variant loads the other in its place when asked, and keeps it until the next switch."""
    loads: list[str] = []

    def loader(variant: str) -> str:
        loads.append(variant)
        return f"{variant} loaded"

    pipelines = load("pipelines").Pipelines({"fast": "fast at start"}, loader, "one at a time")
    assert pipelines.get("fast") == "fast at start"
    assert pipelines.get("dev") == "dev loaded"
    assert list(pipelines.loaded) == ["dev"]
    assert pipelines.get("dev") == "dev loaded"
    assert pipelines.get("fast") == "fast loaded"
    assert loads == ["dev", "fast"]


def test_the_demo_offers_every_variant_on_any_card() -> None:
    """The model picker and the examples follow the offered variants, not what the card holds at the start."""
    assert "for name in BUDGET]" in APP
    assert "for name in PIPELINES" not in APP
    assert "PIPELINES.get(variant)(" in APP
