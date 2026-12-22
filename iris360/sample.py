"""Generate panoramas from the command line: ``python -m iris360.sample --prompt "..." [--image photo.jpg]``.

One panorama per seed is written as a PNG with the metadata 360-degree viewers read, and its path is printed on
stdout. Each phase (where the weights are placed and why, the prompt as the enhancer rewrote it, the steps, the decode)
and notes on what the request changed (a photograph conformed to a supported shape, a caption shortened to fit) go to
stderr; ``--quiet`` keeps only warnings and errors. The memory and speed flags are the Python API's
(`iris360.presets.Preset`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

from iris360.names import DEFAULT_VARIANT, IDENTIFIER, REPOSITORY, VARIANTS
from iris360.precision import PRECISIONS
from iris360.saving import JPEG

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iris360.presets import Preset

JPEG_QUALITY: Final = 95
"""The quality a ``--out`` ending in ``.jpg`` or ``.jpeg`` is written with when ``--quality`` is not given."""

MEMORY_FLAGS: Final = ("text_encoder_device", "tiled_decode", "offload")
"""The flags that place the model by hand, besides ``--device``."""


INTERRUPTED: Final = 130
"""The exit status of a run stopped with Ctrl-C, as a shell reports one."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Args:
        argv: Command-line arguments without the program name; None reads ``sys.argv``.

    Returns:
        The exit status: 0 on success, 1 when the request or the weights are refused, 130 when interrupted (Ctrl-C),
        with one line on stderr instead of a traceback.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.prompt.strip() and not args.image:
        parser.error("give --prompt, --image, or both")
    import torch  # noqa: PLC0415  keeps --help free of the heavy imports

    from iris360.errors import PanoramaError  # noqa: PLC0415
    from iris360.progress import show  # noqa: PLC0415

    try:
        preset = placement(args)
    except ValueError as error:
        parser.error(str(error))
    show(quiet=args.quiet)
    try:
        for written in run(args, preset):
            print(written)
    except PanoramaError as error:
        print(f"{IDENTIFIER}.sample: {error}", file=sys.stderr)
        return 1
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"{IDENTIFIER}.sample: the card ran out of memory {out_of_memory(args)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{IDENTIFIER}.sample: interrupted", file=sys.stderr)
        return INTERRUPTED
    return 0


def out_of_memory(args: argparse.Namespace) -> str:
    """Say where the card ran out of memory and what fits instead, from the plan of this card for this request.

    The advice never repeats what was just tried: with hand-set flags it offers the automatic placement only when the
    plan fits the request there, and otherwise says what card the request needs.

    Args:
        args: Parsed arguments of `build_parser`.

    Returns:
        The rest of the sentence that starts "the card ran out of memory".
    """
    import torch  # noqa: PLC0415  heavy import, after the arguments are valid

    from iris360.errors import PanoramaError  # noqa: PLC0415
    from iris360.model import MODELS  # noqa: PLC0415
    from iris360.model.memory import GIB  # noqa: PLC0415
    from iris360.names import find_variant  # noqa: PLC0415

    hand = [f"--{name.replace('_', '-')}" for name in MEMORY_FLAGS if getattr(args, name)]
    hand = (["--device " + args.device] if args.device != "auto" else []) + hand
    where = f"in the placement {' '.join(hand)} set" if hand else "in the automatic placement"
    model = MODELS[find_variant(args.variant).model]
    width = args.width or model.RECIPE.width
    try:
        card = torch.device(args.device if args.device.startswith("cuda") else "cuda")
        total = torch.cuda.get_device_properties(card).total_memory / GIB
        planner = model.memory_planner(args.weights, enhancer=not args.no_enhance)
        plan = planner.plan(total, width=width, photographs=len(args.image))
        plan.check(len(args.image), width)
    except PanoramaError as refusal:
        return f"{where}: {refusal}"
    if hand:
        return f"{where}: without those flags it fits this card as {plan.describe()} ({plan.needed:.1f} GiB planned)"
    return f"{where} ({plan.describe()}), which was planned to fit: send fewer photographs, and report it"


def placement(args: argparse.Namespace) -> Preset:
    """Turn the memory and speed flags into the preset the Python API would load.

    Args:
        args: Parsed arguments of `build_parser`.

    Returns:
        The preset.

    Raises:
        ValueError: The flags cannot go together (offload with another text encoder device, or --compile on the
            8-bit weights).
    """
    from iris360.names import find_variant  # noqa: PLC0415  heavy import, after the arguments are valid
    from iris360.presets import Preset  # noqa: PLC0415
    from iris360.text.enhancer import DEFAULT_ENHANCER  # noqa: PLC0415

    offload = bool(args.offload)
    return Preset(
        name="command line",
        model=find_variant(args.variant).model,
        summary="The flags of the command line.",
        device="cuda" if offload and args.device == "auto" else args.device,
        text_encoder_device=args.text_encoder_device,
        offload=offload,
        tiled_decode=args.tiled_decode,
        compile=args.compile,
        precision=args.precision,
        enhancer=None if args.no_enhance else DEFAULT_ENHANCER,
    )


def run(args: argparse.Namespace, preset: Preset) -> list[Path]:
    """Load the variant the arguments name, placed as `preset` says, and write one panorama per seed.

    Args:
        args: Parsed arguments of `build_parser`.
        preset: The placement and speed options of the flags.

    Returns:
        The written files, in seed order.
    """
    from iris360.names import find_variant  # noqa: PLC0415  heavy import, after the arguments are valid
    from iris360.pipeline import Iris360Pipeline  # noqa: PLC0415

    pipeline = Iris360Pipeline(preset.load(args.weights), find_variant(args.variant))
    written: list[Path] = []
    guidance = {"cfg": args.cfg, "negative": args.negative, "width": args.width, "steps": args.steps}
    for seed in args.seed:
        panorama = pipeline(args.prompt, images=args.image, seed=seed, **guidance)
        for note in panorama.notes:
            print(f"note: {note}", file=sys.stderr)
        target = args.out if len(args.seed) == 1 else args.out.with_stem(f"{args.out.stem}-{seed}")
        written.append(panorama.save(target, quality=quality(args), description=args.prompt))
    return written


def quality(args: argparse.Namespace) -> int | None:
    """Return the JPEG quality to write with: the flag's, or `JPEG_QUALITY` when the output is a JPEG.

    Args:
        args: Parsed arguments of `build_parser`.

    Returns:
        The quality, or None for a PNG (a quality given for a PNG is passed on, and refused by the writer).
    """
    if args.quality is not None or args.out.suffix.lower() not in JPEG:
        return int(args.quality) if args.quality is not None else None
    return JPEG_QUALITY


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the command."""
    parser = argparse.ArgumentParser(
        prog=f"python -m {IDENTIFIER}.sample",
        description="Turn a caption, up to four photographs, or both into a 360-degree equirectangular panorama.",
    )
    parser.add_argument("--prompt", default="", help="the caption: the place, its things, materials and light")
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="send the prompt as typed: no rewrite by direction (a prompt without photos is rewritten by default)",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        type=Path,
        help="a photograph of the place; repeat for up to 4 (the first is placed straight ahead unless the caption "
        "names directions)",
    )
    variants = ", ".join(f"{item.name} ({item.summary})" for item in VARIANTS.values())
    parser.add_argument("--variant", choices=list(VARIANTS), default=DEFAULT_VARIANT, help=variants)
    parser.add_argument(
        "--precision",
        choices=PRECISIONS,
        default="auto",
        help="auto: the 8-bit weights (full precision for base); bf16: full precision",
    )
    parser.add_argument("--width", type=int, help="output width; the height is half (3200, the only width)")
    parser.add_argument("--steps", type=int, help="sampling steps (default: the variant's)")
    parser.add_argument("--cfg", type=float, help="guidance scale, base only (default: the variant's)")
    parser.add_argument("--negative", help='negative prompt, base only (default: the model\'s own; "" for none)')
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="one panorama per seed (default: 0)")
    parser.add_argument(
        "--out", type=Path, default=Path("panorama.png"), help="the PNG or JPEG to write (default: panorama.png)"
    )
    parser.add_argument("--quality", type=int, help=f"JPEG quality, 1 to 95 (default {JPEG_QUALITY} for .jpg)")
    parser.add_argument("--weights", default=REPOSITORY, help="a Hugging Face repository or a local copy of it")
    parser.add_argument(
        "--device", default="auto", help="auto (the fastest placement that fits the card), cuda, cuda:N, mps or cpu"
    )
    parser.add_argument(
        "--text-encoder-device", help="where the text encoder lives and runs, such as cpu (default: with --device)"
    )
    parser.add_argument(
        "--tiled-decode", action="store_true", help="decode in tiles: 4.0 GiB of the card instead of 27.4 GiB"
    )
    parser.add_argument(
        "--offload", action="store_true", help="keep every part in host memory and copy one at a time to the card"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="compile the transformer, with --precision bf16 (pays off over many seeds)",
    )
    parser.add_argument("--quiet", action="store_true", help="print only warnings and errors on stderr")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
