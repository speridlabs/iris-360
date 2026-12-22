"""Turn every photograph of a folder into a panorama, with one loaded pipeline.

Each photograph is placed straight ahead and the model generates the rest of the place around it; a prompt, when given,
describes what the photograph does not show. A photograph the model cannot take (too small, too elongated, unreadable)
is reported and skipped. Run it from the repository's root:

    uv run python examples/photo_batch.py photos/ --out panoramas
    uv run python examples/photo_batch.py photos/ --prompt "a warm evening light" --variant fast
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

from iris360 import Iris360Pipeline, PanoramaError
from iris360.progress import show

if TYPE_CHECKING:
    from collections.abc import Sequence

PHOTOGRAPHS: Final = (".jpg", ".jpeg", ".png", ".webp")
"""The suffixes read as photographs."""


def main(argv: Sequence[str] | None = None) -> int:
    """Generate one panorama per photograph of a folder.

    Args:
        argv: Command-line arguments without the program name; None reads ``sys.argv``.

    Returns:
        0 when the batch ran (skipped photographs included), 1 when the weights or the placement were refused.
    """
    args = parser().parse_args(argv)
    show()
    photographs = sorted(path for path in args.folder.iterdir() if path.suffix.lower() in PHOTOGRAPHS)
    try:
        pipeline = Iris360Pipeline.from_pretrained(args.weights, variant=args.variant, device=args.device)
    except PanoramaError as error:
        print(f"photo_batch: {error}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for photograph in photographs:
        try:
            panorama = pipeline(args.prompt, images=[photograph], seed=args.seed)
        except PanoramaError as error:
            print(f"skipped {photograph.name}: {error}", file=sys.stderr)
            continue
        print(panorama.save(args.out / f"{photograph.stem}.png", description=args.prompt))
    return 0


def parser() -> argparse.ArgumentParser:
    """Return the argument parser of the example."""
    options = argparse.ArgumentParser(description="One panorama per photograph of a folder.")
    options.add_argument("folder", type=Path, help="a folder of photographs (.jpg, .jpeg, .png, .webp)")
    options.add_argument("--prompt", default="", help="what the photographs do not show (default: nothing)")
    options.add_argument("--out", type=Path, default=Path("panoramas"), help="the folder to write the PNGs to")
    options.add_argument("--variant", default="dev", help="dev, fast or base (default: dev)")
    options.add_argument("--seed", type=int, default=0, help="the seed of every panorama (default: 0)")
    options.add_argument("--weights", default="speridlabs/iris-360", help="the model repository or a local copy")
    options.add_argument("--device", default="auto", help="auto, cuda, cuda:N, mps or cpu (default: auto)")
    return options


if __name__ == "__main__":
    raise SystemExit(main())
