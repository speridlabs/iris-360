"""Place a variant on a card by hand, and generate one panorama.

``device="auto"`` already picks the fastest placement that fits the card; this example sets one by hand:

- ``host``: the text encoder lives and runs in host memory, the rest on the card, tiled decode. A prompt fits a 24 GB
  card;
- ``parked``: the same, but the text encoder is copied to the card for each new prompt (faster to encode; the card
  then holds it too for a moment);
- ``tiled``: everything on the card, tiled decode;
- ``offload``: every component waits in host memory and only the one at work is on the card, tiled decode. Its host
  copies are pinned when the machine has the memory for it.

A tiled decode can leave a soft band on a smooth sky. Run it from the repository's root:

    uv run python examples/low_memory.py "a quiet alpine lake at dawn" --placement host --out lake.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from iris360 import Iris360Pipeline, PanoramaError
from iris360.progress import show

if TYPE_CHECKING:
    from collections.abc import Sequence

type Placement = Literal["host", "parked", "tiled", "offload"]
PLACEMENTS: Final[tuple[Placement, ...]] = ("host", "parked", "tiled", "offload")


def placed(placement: Placement, args: argparse.Namespace) -> Iris360Pipeline:
    """Load the variant and place it as asked.

    Args:
        placement: Where the components live.
        args: The parsed arguments: weights, variant and device.

    Returns:
        The placed pipeline.

    Raises:
        PanoramaError: The weights or the placement were refused (parking and offloading need a CUDA card).
    """
    if placement == "offload":
        pipeline = Iris360Pipeline.from_pretrained(args.weights, variant=args.variant, device="cpu")
        pipeline.model.enable_model_cpu_offload(args.device)
    else:
        apart = "cpu" if placement in {"host", "parked"} else None
        pipeline = Iris360Pipeline.from_pretrained(
            args.weights, variant=args.variant, device=args.device, text_encoder_device=apart
        )
        if placement == "parked":
            pipeline.model.park_text_encoder(args.device)
    pipeline.model.enable_vae_tiling()
    return pipeline


def main(argv: Sequence[str] | None = None) -> int:
    """Generate one panorama with a hand-set placement.

    Args:
        argv: Command-line arguments without the program name; None reads ``sys.argv``.

    Returns:
        0 when the panorama was written, 1 when the weights, the placement or the request were refused.
    """
    args = parser().parse_args(argv)
    show()
    try:
        pipeline = placed(args.placement, args)
        panorama = pipeline(args.prompt, seed=args.seed)
    except PanoramaError as error:
        print(f"low_memory: {error}", file=sys.stderr)
        return 1
    print(panorama.save(args.out, description=args.prompt))
    return 0


def parser() -> argparse.ArgumentParser:
    """Return the argument parser of the example."""
    options = argparse.ArgumentParser(description="One panorama with a hand-set memory placement.")
    options.add_argument("prompt", help="the prompt")
    options.add_argument("--placement", choices=PLACEMENTS, default="host", help="host, parked, tiled or offload")
    options.add_argument("--out", type=Path, default=Path("panorama.png"), help="the PNG to write")
    options.add_argument("--variant", default="dev", help="dev, fast or base (default: dev)")
    options.add_argument("--seed", type=int, default=0, help="the seed (default: 0)")
    options.add_argument("--weights", default="speridlabs/iris-360", help="the model repository or a local copy")
    options.add_argument("--device", default="cuda", help="the card: cuda or cuda:N; cpu runs host and tiled slowly")
    return options


if __name__ == "__main__":
    raise SystemExit(main())
