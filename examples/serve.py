"""A minimal HTTP worker: it loads a variant once and answers panorama requests, one at a time.

One loaded pipeline serves one request at a time, so the server is single-threaded: requests that arrive meanwhile wait
in the socket's queue. For more throughput run one worker a GPU behind your own queue or load balancer. Run it from
the repository's root:

    uv run python examples/serve.py --variant dev --port 8360

and ask it for a panorama:

    curl -s localhost:8360/panorama -d '{"prompt": "a quiet alpine lake at dawn", "seed": 7}' -o lake.jpg

The body is JSON: ``prompt`` (text), ``seed`` (integer), ``images`` (up to four photographs as base64 JPEG or PNG; the
first is placed straight ahead) and ``format`` (``"jpeg"``, the default, or ``"png"``); any other field is refused
with a 400. The answer is the panorama with
its 360-degree metadata, or a JSON error: 400 for a request the model was not trained for, 500 otherwise.
``GET /health`` answers 200 once the model is loaded. It listens on 127.0.0.1 unless told otherwise.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Final

from PIL import Image

from iris360 import Iris360Pipeline, PanoramaError
from iris360.precision import PRECISIONS
from iris360.progress import show

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_BODY: Final = 64 * 1024 * 1024
"""The largest request body read, in bytes."""
JPEG_QUALITY: Final = 92
FORMATS: Final = {"jpeg": (".jpg", "image/jpeg"), "png": (".png", "image/png")}
FIELDS: Final = frozenset({"prompt", "seed", "images", "format"})
"""The fields a request may hold; any other is refused, so a misspelt or unsupported one is never ignored."""


class BadRequestError(ValueError):
    """The body is not a request this worker reads."""


def request_of(body: bytes) -> tuple[str, int, list[Image.Image], str]:
    """Read a request body.

    Args:
        body: The JSON body.

    Returns:
        The prompt, the seed, the photographs and the output format.

    Raises:
        BadRequestError: The body is not JSON of the expected shape, or holds a field this worker does not read.
    """
    try:
        data = json.loads(body)
        unknown = sorted(set(data) - FIELDS)
        photographs: list[Image.Image] = [
            Image.open(io.BytesIO(base64.b64decode(item))) for item in data.get("images", [])
        ]
        prompt, seed, kind = str(data.get("prompt", "")), int(data.get("seed", 0)), str(data.get("format", "jpeg"))
    except (json.JSONDecodeError, binascii.Error, OSError, TypeError, ValueError, AttributeError) as error:
        msg = f"the body is not a panorama request: {error}"
        raise BadRequestError(msg) from error
    if unknown:
        msg = f"unknown fields {', '.join(unknown)}: a request holds {', '.join(sorted(FIELDS))}"
        raise BadRequestError(msg)
    if kind not in FORMATS:
        msg = f"format is one of {', '.join(FORMATS)}"
        raise BadRequestError(msg)
    return prompt, seed, photographs, kind


def handler(pipeline: Iris360Pipeline) -> type[BaseHTTPRequestHandler]:
    """Return a request handler that generates with this pipeline."""

    class Handler(BaseHTTPRequestHandler):
        """Answers ``POST /panorama`` and ``GET /health``."""

        def do_GET(self) -> None:
            """Answer the health check."""
            if self.path != "/health":
                self.answer(HTTPStatus.NOT_FOUND, b'{"error": "not found"}', "application/json")
                return
            self.answer(HTTPStatus.OK, b'{"status": "ready"}', "application/json")

        def do_POST(self) -> None:
            """Generate one panorama and send it back."""
            length = int(self.headers.get("Content-Length", "0"))
            if self.path != "/panorama" or not 0 < length <= MAX_BODY:
                self.fail(HTTPStatus.BAD_REQUEST, "POST a JSON body to /panorama")
                return
            try:
                prompt, seed, photographs, kind = request_of(self.rfile.read(length))
                panorama = pipeline(prompt, images=photographs, seed=seed)
            except (BadRequestError, PanoramaError) as error:
                self.fail(HTTPStatus.BAD_REQUEST, str(error))
                return
            suffix, media = FORMATS[kind]
            with tempfile.TemporaryDirectory() as folder:
                quality = JPEG_QUALITY if kind == "jpeg" else None
                written = panorama.save(Path(folder) / f"panorama{suffix}", quality=quality, description=prompt)
                self.answer(HTTPStatus.OK, written.read_bytes(), media)

        def fail(self, status: HTTPStatus, message: str) -> None:
            """Send a JSON error."""
            self.answer(status, json.dumps({"error": message}).encode(), "application/json")

        def answer(self, status: HTTPStatus, body: bytes, media: str) -> None:
            """Send a body with its status and type."""
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def make_server(pipeline: Iris360Pipeline, host: str = "127.0.0.1", port: int = 8360) -> HTTPServer:
    """Return a single-threaded server that answers with this pipeline (port 0 picks a free one)."""
    return HTTPServer((host, port), handler(pipeline))


def main(argv: Sequence[str] | None = None) -> int:
    """Load a variant once and serve it until interrupted.

    Args:
        argv: Command-line arguments without the program name; None reads ``sys.argv``.

    Returns:
        0 after an interrupt, 1 when the weights or the placement were refused.
    """
    args = parser().parse_args(argv)
    show()
    try:
        pipeline = Iris360Pipeline.from_pretrained(
            args.weights, variant=args.variant, device=args.device, precision=args.precision
        )
        if args.compile:
            pipeline.model.compile()
    except PanoramaError as error:
        print(f"serve: {error}", file=sys.stderr)
        return 1
    server = make_server(pipeline, args.host, args.port)
    print(f"serving {args.variant} on http://{args.host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


def parser() -> argparse.ArgumentParser:
    """Return the argument parser of the example."""
    options = argparse.ArgumentParser(description="A minimal panorama worker: load once, answer one request at a time.")
    options.add_argument("--variant", default="dev", help="dev, fast or base (default: dev)")
    options.add_argument("--precision", choices=PRECISIONS, default="auto", help="auto (8-bit weights) or bf16")
    options.add_argument("--compile", action="store_true", help="compile the transformer before serving (bf16)")
    options.add_argument("--host", default="127.0.0.1", help="the address to listen on (default: 127.0.0.1)")
    options.add_argument("--port", type=int, default=8360, help="the port to listen on (default: 8360)")
    options.add_argument("--weights", default="speridlabs/iris-360", help="the model repository or a local copy")
    options.add_argument("--device", default="auto", help="auto, cuda, cuda:N, mps or cpu (default: auto)")
    return options


if __name__ == "__main__":
    raise SystemExit(main())
