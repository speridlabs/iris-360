"""The demo of the Hugging Face Space: a caption, photographs, or both, into a 360-degree panorama.

The Space offers ``fast`` (selected first) and ``dev``; the guided ``base`` is a research model and is never offered
here. As in Speridlabs' earlier Spaces, ``spaces`` is imported before the models so ZeroGPU defers their CUDA
placement, the models are loaded once when the app starts and placed on ``cuda`` there (ZeroGPU discourages moving
them inside a GPU function), and each request borrows the GPU for a duration that depends on the variant and on the
number of photographs. The two variants share one text encoder and one autoencoder. The examples are
``examples/presets.json``.

Run it locally with ``uv sync --extra demo`` and ``uv run python demo/app.py``. On a local card both variants are
loaded when the package's memory plan says they fit on it together. Otherwise the card holds one at a time, placed by
the package as the Python API places it: ``fast`` first, and a request for the other variant loads it in its place;
the page says so.
"""

from __future__ import annotations

import os
import random
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import gradio as gr
import torch

if TYPE_CHECKING:
    from gallery import Example

type Result = tuple[str, object, str, int, str]
"""The 360 viewer of the panorama, the panorama image, the path of its PNG, the seed used, and the prompt the model
received with the request's notes."""
type Generate = Callable[[str, str, Sequence[str] | None, float, bool, bool, float, bool, bool], Result]

ON_ZEROGPU: Final = os.environ.get("SPACES_ZERO_GPU", "").lower() in {"1", "t", "true"}
"""Whether the app runs on a ZeroGPU Space: Hugging Face sets ``SPACES_ZERO_GPU`` there, and ``spaces`` reads the same
variable. Having ``spaces`` installed is not enough: on a local card it would load both variants on the GPU at once and
run out of memory."""

zerogpu: Callable[..., Callable[[Generate], Generate]] | None = None
if ON_ZEROGPU:
    import spaces  # imported before the models so that ZeroGPU defers their CUDA placement

    zerogpu = spaces.GPU

# The package is imported after spaces on purpose: ZeroGPU must be in place before any model touches CUDA.
from gallery import PANORAMAS, read_examples  # noqa: E402  beside this file, on a script's path
from iris360 import InvalidRequestError, Iris360Pipeline  # noqa: E402
from iris360.model import MODELS  # noqa: E402
from iris360.model.memory import GIB  # noqa: E402
from iris360.model.memory import fit_together as together  # noqa: E402
from iris360.names import DISPLAY_NAME, GITHUB, IDENTIFIER, PROJECT_PAGE, REPOSITORY, VARIANTS  # noqa: E402
from pipelines import Pipelines  # noqa: E402  beside this file, on a script's path
from theme import CSS, SCRIPT, header, theme  # noqa: E402  beside this file, on a script's path
from viewer import viewer  # noqa: E402  beside this file, on a script's path

WEIGHTS: Final = os.environ.get(f"{IDENTIFIER.upper()}_WEIGHTS", REPOSITORY)
"""The model repository, or a local copy of it."""

GPU_SIZE: Final = "xlarge"
"""The full 96 GB ZeroGPU card: both variants stay placed on it and decode whole."""

BUDGET: Final[dict[str, tuple[int, int]]] = {"fast": (32, 15), "dev": (110, 40)}
"""The variants the Space offers, in the order shown, and the GPU seconds a request may take: for a prompt, and
added per photograph. The first one opens selected: `fast`, 8 steps; `dev`, 50 steps, is one click away. Measured
on the Space on December 21, 2026, a prompt with its rewrite: `fast` 36 s, `dev` 115 s, from the request to the
answer. ZeroGPU counts the full card twice and gives a visitor without an account 120 s a day, so `fast` asks for as
little as it needs: one request fits."""

DEV_STEPS: Final = (20, 50, 80)
"""The steps `dev` takes in the Space: the fewest, its own and the most; `fast` takes its 8 alone."""
DEV_SECONDS_PER_STEP: Final = 1.8
"""GPU seconds of one `dev` step at 3200, from the 110 s budget of its 50 steps: a budget for other step counts."""

REWRITE_SECONDS: Final = 13
"""GPU seconds added for a request whose prompt the enhancer rewrites (10 to 12 s measured with 8-bit weights)."""

OUTPUT: Final = Path(tempfile.gettempdir()) / "iris-360-panoramas"
"""Where the panoramas are saved; the page may serve files from here, for the 360 viewer."""

PLATFORM: Final = "https://app.speridlabs.com/"
"""The Speridlabs platform, where iris-360 Pro runs: free to try."""
LINKS: Final = {
    "Try it free": PLATFORM,
    "Research": PROJECT_PAGE,
    "Code": GITHUB,
    "Weights": f"https://huggingface.co/{REPOSITORY}",
}
"""The header's buttons, in the order shown: the platform first, then the project page, the code and the weights."""
TAGLINE: Final = (
    "<strong>iris-360 Dev, with open weights.</strong> Describe a world, or give photos of a place, and it imagines "
    "or rebuilds the whole place around you as a 3K panorama in 360°. Pick an example below, or "
    "<em>describe your own.</em>"
)
MAX_SEED: Final = 2**31 - 1
MAX_PHOTOGRAPHS: Final = 4
WIDTH: Final = 3200
EXAMPLES: Final = Path(__file__).resolve().parent / "examples"


FIRST: Final = "fast"
"""The variant a card too small for both loads first: it holds it in 8 steps where `dev` takes 50."""

ONE_AT_A_TIME: Final = (
    "This card holds one model at a time: the first request after switching between Fast and Dev loads the other."
)
"""What the page says on a local card that cannot hold every variant together."""


def load_alone(variant: str) -> Iris360Pipeline:
    """Load one variant alone with the package's own placement: the 8-bit weights, placed for the card."""
    return Iris360Pipeline.from_pretrained(WEIGHTS, variant=variant)


def load_pipelines() -> Pipelines[Iris360Pipeline]:
    """Load the offered variants: all of them sharing one text encoder and autoencoder, or one at a time.

    On ZeroGPU all are loaded on the CPU and placed on cuda here, as ZeroGPU asks. On a local card all are loaded
    there only when the package's prices say they fit together (`fit_together`); otherwise `FIRST` is loaded with
    ``device="auto"``, the package's own placement, and a request for another variant loads it in its place.

    Returns:
        The pipelines in memory, how to load another, and a note for the page when the card holds one at a time.

    Raises:
        RuntimeError: An offered variant is not guidance-distilled (the guided base is not for the Space).
    """
    guided = [name for name in BUDGET if not MODELS[VARIANTS[name].model].RECIPE.guidance_distilled]
    if guided:
        msg = f"the Space offers guidance-distilled variants only, not {guided}"
        raise RuntimeError(msg)
    if zerogpu is None and not fit_together():
        return Pipelines({FIRST: load_alone(FIRST)}, load_alone, ONE_AT_A_TIME)
    device = "cpu" if zerogpu is not None else "cuda"
    pipelines: dict[str, Iris360Pipeline] = {}
    for name in BUDGET:
        first = next(iter(pipelines.values()), None)
        pipelines[name] = Iris360Pipeline.from_pretrained(WEIGHTS, variant=name, device=device, share=first)
    for pipeline in pipelines.values():
        pipeline.model.to("cuda")
    return Pipelines(pipelines, load_alone)


def fit_together() -> bool:
    """Whether the local card holds every offered variant at once, by the package's own prices (`fit_together`)."""
    if not torch.cuda.is_available():
        return False
    planners = [MODELS[VARIANTS[name].model].memory_planner(WEIGHTS) for name in BUDGET]
    total = torch.cuda.get_device_properties(0).total_memory / GIB
    return together(planners, total, width=WIDTH, photographs=MAX_PHOTOGRAPHS)


PIPELINES: Final = load_pipelines()
PRESETS: Final = read_examples(EXAMPLES / "presets.json", BUDGET)


def duration(  # noqa: PLR0913, PLR0917  ZeroGPU calls it with generate's arguments, positionally
    variant: str,
    prompt: str,
    photographs: Sequence[str] | None,
    seed: float,  # noqa: ARG001  part of generate's arguments
    randomize: bool,  # noqa: ARG001  part of generate's arguments
    enhance: bool,
    steps: float,
    no_people: bool,  # noqa: ARG001  part of generate's arguments
    with_photographs: bool,
) -> int:
    """Return the GPU seconds a request may take: a base per variant and its steps, per photograph, and the rewrite.

    The prompt enhancer rewrites a prompt alone, and a prompt with photographs only when the request asks for it.
    """
    caption, per_photograph = BUDGET[variant]
    if variant == "dev":
        caption = round(caption + (int(steps) - DEV_STEPS[1]) * DEV_SECONDS_PER_STEP)
    rewritten = enhance and prompt.strip() and (not photographs or with_photographs)
    return caption + per_photograph * len(photographs or ()) + (REWRITE_SECONDS if rewritten else 0)


def on_gpu(function: Generate) -> Generate:
    """Borrow the ZeroGPU card for each call, for the seconds `duration` gives; elsewhere run the call directly."""
    if zerogpu is None:
        return function
    return zerogpu(duration=duration, size=GPU_SIZE)(function)


@on_gpu
def generate(  # noqa: PLR0913, PLR0917  Gradio passes the inputs positionally
    variant: str,
    prompt: str,
    photographs: Sequence[str] | None,
    seed: float,
    randomize: bool,
    enhance: bool,
    steps: float,
    no_people: bool,
    with_photographs: bool,
) -> Result:
    """Generate one panorama.

    Args:
        variant: Name of the variant to use.
        prompt: The caption; may be empty when photographs are given.
        photographs: Paths of up to four photographs; the first is placed straight ahead unless the caption names
            directions, which then set the heading.
        seed: Seed of the starting noise.
        randomize: Draw a new seed instead.
        enhance: Let the prompt enhancer rewrite the prompt by direction first.
        steps: Sampling steps of `dev`; `fast` always takes its own.
        no_people: Say in the caption that no people are present.
        with_photographs: Rewrite a prompt that comes with photographs too (by default it is sent as typed).

    Returns:
        The 360 viewer of the panorama, the panorama image, the path of its PNG with 360 metadata, the seed
        used, and the prompt the model received with the request's notes.

    Raises:
        gr.Error: The request is one the variant was not trained for; the message says why.
    """
    paths = list(photographs or ())
    if len(paths) > MAX_PHOTOGRAPHS:
        msg = f"Give at most {MAX_PHOTOGRAPHS} photographs."
        raise gr.Error(msg)
    chosen = random.randint(0, MAX_SEED) if randomize else int(seed)  # noqa: S311  a seed for a picture, not a secret
    rewrite = False if not enhance else (True if with_photographs and paths else None)
    try:
        panorama = PIPELINES.get(variant)(
            prompt,
            images=paths,
            seed=chosen,
            steps=int(steps) if variant == "dev" else None,
            no_people=no_people,
            enhance=rewrite,
        )
    except InvalidRequestError as error:
        raise gr.Error(str(error)) from error
    OUTPUT.mkdir(parents=True, exist_ok=True)
    saved = panorama.save(Path(tempfile.mkdtemp(dir=OUTPUT)) / f"panorama-{chosen}.png", description=prompt)
    sent = panorama.prompt
    told = f"**Prompt the model received** ({sent.reason}):\n\n{sent.text}\n\n" if sent and sent.rewritten else ""
    notes = told + "\n".join(f"- {note}" for note in panorama.notes)
    asked = " ".join(prompt.split()) or f"{len(paths)} photo{'s' if len(paths) != 1 else ''}"
    return viewer(saved, "Made here", asked, detail(variant, chosen)), panorama.image(), str(saved), chosen, notes


def detail(variant: str, seed: int) -> str:
    """Return the settings a panorama was made with, as the viewer shows them under it."""
    return f"{variant} · seed {seed} · 3K · 360°"


def shown(example: Example) -> str:
    """Return the viewer of an example made beforehand."""
    return viewer(example.made(), "Example", example.prompt, detail(example.variant, example.seed))


def pick(event: gr.SelectData) -> tuple[str, str, str, int, str]:
    """Open a picked example in the viewer and load its request."""
    example = GALLERY[event.index]
    return shown(example), example.prompt, example.variant, example.seed, ""


def attach(files: Sequence[str] | None, current: list[str]) -> tuple[list[str], gr.Gallery, gr.Button]:
    """Add photographs to the request, at most `MAX_PHOTOGRAPHS`, and show them above the prompt.

    Args:
        files: The paths of the photographs just added.
        current: The paths of the photographs already in the request.

    Returns:
        The photographs of the request, their thumbnails and the button that clears them.
    """
    paths = [*current, *(files or ())][:MAX_PHOTOGRAPHS]
    return paths, gr.Gallery(value=paths, visible=bool(paths)), gr.Button(visible=bool(paths))


def clear() -> tuple[list[str], gr.Gallery, gr.Button]:
    """Take every photograph out of the request."""
    return [], gr.Gallery(value=None, visible=False), gr.Button(visible=False)


def steps_of(variant: str) -> gr.Slider:
    """Return the steps control for a variant: `dev` chooses its steps, `fast` always takes its own 8."""
    if variant == "dev":
        return gr.Slider(value=DEV_STEPS[1], interactive=True, label=f"Steps · dev, {DEV_STEPS[0]} to {DEV_STEPS[2]}")
    return gr.Slider(value=8, interactive=False, label="Steps · fast always takes 8")


def page_settings() -> dict[str, object]:
    """Return the page's theme, stylesheet and script, which Gradio 6 takes in `launch`."""
    return {"theme": theme(), "css": CSS.read_text(encoding="utf-8"), "js": SCRIPT}


GALLERY: Final = [example for example in PRESETS if example.thumbnail() is not None]
"""The examples with a panorama made beforehand, in the order shown."""
NAMES: Final = {"fast": "Fast", "dev": "Dev"}
"""How the model picker names the variants."""


@dataclass(frozen=True, slots=True)
class Composer:
    """The controls of the composer: what a request reads, and the buttons that act on it."""

    prompt: gr.Textbox
    photographs: gr.State
    thumbs: gr.Gallery
    add: gr.UploadButton
    remove: gr.Button
    variant: gr.Radio
    enhance: gr.Checkbox
    options: gr.Button
    run: gr.Button
    seed: gr.Number
    steps: gr.Slider
    randomize: gr.Checkbox
    no_people: gr.Checkbox
    with_photographs: gr.Checkbox

    def inputs(self) -> list[gr.components.Component | gr.State]:
        """Return the controls in the order of `generate`'s arguments."""
        return [
            self.variant,
            self.prompt,
            self.photographs,
            self.seed,
            self.randomize,
            self.enhance,
            self.steps,
            self.no_people,
            self.with_photographs,
        ]


def composer(first: Example | None) -> Composer:
    """Build the composer inside the open group: its label, the photos, the prompt, a tray of controls, the options.

    Args:
        first: The example the page opens on, whose prompt and seed fill the composer, or None.

    Returns:
        The composer's controls.
    """
    start = next(iter(BUDGET))
    with gr.Column(elem_id="sl-composer"):
        gr.HTML(PROMPT_LABEL, padding=False)
        thumbs = gr.Gallery(
            visible=False,
            columns=4,
            height=88,
            object_fit="cover",
            allow_preview=False,
            show_label=False,
            elem_id="sl-thumbs",
        )
        prompt = gr.Textbox(
            value=first.prompt if first else "",
            show_label=False,
            container=False,
            lines=2,
            max_lines=8,
            placeholder="Describe a place: its things, their materials and colours, the light. Or add photos.",
            elem_id="sl-prompt",
        )
        with gr.Row(elem_id="sl-tray"):
            add = gr.UploadButton(
                "+ Photos", file_count="multiple", file_types=["image"], size="sm", scale=0, elem_id="sl-add"
            )
            remove = gr.Button("Clear photos", visible=False, size="sm", scale=0, elem_id="sl-clear")
            names = [(NAMES.get(name, name), name) for name in BUDGET]
            variant = gr.Radio(names, value=start, show_label=False, container=False, elem_id="sl-model", scale=0)
            enhance = gr.Checkbox(value=True, label="Enhance prompt", container=False, elem_id="sl-enhance", scale=0)
            options = gr.Button("Options", size="sm", scale=0, elem_id="sl-options")
            run = gr.Button("Generate", variant="primary", elem_id="generate", scale=0)
        with gr.Group(elem_id="sl-panel"):
            with gr.Row():
                seed = gr.Number(value=first.seed if first else 0, precision=0, label="Seed")
                steps = gr.Slider(DEV_STEPS[0] if start == "dev" else 8, DEV_STEPS[2], step=1)
            with gr.Row():
                randomize = gr.Checkbox(value=False, label="Random seed")
                no_people = gr.Checkbox(value=True, label="No people in the scene")
                with_photographs = gr.Checkbox(value=False, label="Also enhance prompts with photos")
    return Composer(
        prompt,
        gr.State([]),
        thumbs,
        add,
        remove,
        variant,
        enhance,
        options,
        run,
        seed,
        steps,
        randomize,
        no_people,
        with_photographs,
    )


PROMPT_LABEL: Final = (
    '<div class="sl-field"><b>Your prompt</b>'
    f"<span>Describe a place, add up to {MAX_PHOTOGRAPHS} photos of it, or both</span></div>"
)
"""The line above the prompt that says what goes there."""

TOGGLE_OPTIONS: Final = "() => { document.body.classList.toggle('sl-options-open'); }"
"""Opens and closes the options under the composer, in the browser alone."""


def interface() -> gr.Blocks:
    """Build the page: the header, the 360 viewer across the page, the composer with its options, the examples."""
    with gr.Blocks(title=f"{DISPLAY_NAME} · Speridlabs") as page:
        note = f" {PIPELINES.note}" if PIPELINES.note else ""
        gr.HTML(header(DISPLAY_NAME, TAGLINE + note, LINKS), padding=False)
        first = GALLERY[0] if GALLERY else None
        # One box: the viewer on top and the composer under it.
        with gr.Group(elem_id="sl-stage"):
            view = gr.HTML(shown(first) if first else viewer(None), elem_id="iris-viewer", padding=False)
            form = composer(first)
        with gr.Accordion("Prompt the model received, and the files", open=False, elem_id="sl-details"):
            notes = gr.Markdown(elem_id="iris-notes")
            with gr.Row():
                download = gr.File(label="PNG with 360 metadata, full size")
                image = gr.Image(label="Flat panorama", type="pil")
        gr.HTML(
            '<div class="sl-section">Examples — click one to open it in 360° and load its prompt</div>', padding=False
        )
        gallery = gr.Gallery(
            [(str(example.thumbnail()), example.prompt) for example in GALLERY],
            columns=4,
            height="auto",
            object_fit="cover",
            allow_preview=False,
            show_label=False,
            elem_classes="sl-presets",
        )
        page.load(steps_of, form.variant, form.steps)
        form.variant.change(steps_of, form.variant, form.steps)
        form.options.click(None, None, None, js=TOGGLE_OPTIONS)
        form.add.upload(attach, [form.add, form.photographs], [form.photographs, form.thumbs, form.remove])
        form.remove.click(clear, None, [form.photographs, form.thumbs, form.remove])
        gallery.select(pick, None, [view, form.prompt, form.variant, form.seed, notes])
        gr.on(
            [form.run.click, form.prompt.submit],
            generate,
            form.inputs(),
            [view, image, download, form.seed, notes],
            show_progress_on=view,
        )
    return page


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    interface().queue(max_size=20).launch(allowed_paths=[str(OUTPUT), str(PANORAMAS)], **page_settings())
