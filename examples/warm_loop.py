"""Load a variant once and generate one panorama per prompt, the way a service keeps the model warm.

The first panorama pays for loading the weights (and for compiling, with ``--compile``); every one after it pays only
for its own steps. Run it from the repository's root:

    uv run python examples/warm_loop.py prompts.txt --out panoramas
    uv run python examples/warm_loop.py prompts.txt --variant fast --precision bf16 --compile

``prompts.txt`` holds one prompt a line; panorama ``i`` uses seed ``--seed + i``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from iris360 import Iris360Pipeline, PanoramaError
from iris360.precision import PRECISIONS
from iris360.progress import show

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Generate the panoramas of a file of prompts with one loaded pipeline.

    Args:
        argv: Command-line arguments without the program name; None reads ``sys.argv``.

    Returns:
        0 when every panorama was written, 1 when the weights or a request were refused.
    """
    args = parser().parse_args(argv)
    show()
    prompts = [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
    try:
        pipeline = Iris360Pipeline.from_pretrained(
            args.weights, variant=args.variant, device=args.device, precision=args.precision
        )
        if args.compile:
            pipeline.model.compile()
        args.out.mkdir(parents=True, exist_ok=True)
        for index, prompt in enumerate(prompts):
            started = time.perf_counter()
            panorama = pipeline(prompt, seed=args.seed + index)
            written = panorama.save(args.out / f"{index:03d}.png", description=prompt)
            print(f"{written}  {time.perf_counter() - started:.1f} s")
    except PanoramaError as error:
        print(f"warm_loop: {error}", file=sys.stderr)
        return 1
    return 0


def parser() -> argparse.ArgumentParser:
    """Return the argument parser of the example."""
    options = argparse.ArgumentParser(description="One loaded pipeline, one panorama per prompt.")
    options.add_argument("prompts", type=Path, help="a text file with one prompt a line")
    options.add_argument("--out", type=Path, default=Path("panoramas"), help="the folder to write the PNGs to")
    options.add_argument("--variant", default="dev", help="dev, fast or base (default: dev)")
    options.add_argument("--seed", type=int, default=0, help="the seed of the first panorama (default: 0)")
    options.add_argument("--precision", choices=PRECISIONS, default="auto", help="auto (8-bit weights) or bf16")
    options.add_argument("--compile", action="store_true", help="compile the transformer first (bf16)")
    options.add_argument("--weights", default="speridlabs/iris-360", help="the model repository or a local copy")
    options.add_argument("--device", default="auto", help="auto, cuda, cuda:N, mps or cpu (default: auto)")
    return options


if __name__ == "__main__":
    raise SystemExit(main())
