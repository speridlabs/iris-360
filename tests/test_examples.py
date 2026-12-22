"""Every example of ``examples/`` runs on the tiny repository: the warm loop, the batch, the service, the placement."""

from __future__ import annotations

import base64
import http.client
import io
import json
import threading
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from examples import low_memory, photo_batch, serve, warm_loop
from iris360 import Iris360Pipeline

if TYPE_CHECKING:
    from pathlib import Path

TINY = ["--variant", "fast", "--device", "cpu"]


@pytest.mark.usefixtures("tiny_recipes")
def test_the_warm_loop_writes_one_panorama_per_prompt(repository: Path, tmp_path: Path) -> None:
    """The warm loop writes one panorama per prompt with one loaded pipeline."""
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("a quiet lake\n\na harbour at night\n")
    out = tmp_path / "out"
    assert warm_loop.main([str(prompts), "--out", str(out), "--weights", str(repository), *TINY]) == 0
    assert sorted(path.name for path in out.iterdir()) == ["000.png", "001.png"]


@pytest.mark.usefixtures("tiny_recipes")
def test_the_batch_makes_a_panorama_of_each_photograph_and_skips_what_it_cannot_take(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The batch makes a panorama of each photograph and skips what it cannot take."""
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (300, 200), "green").save(photos / "garden.jpg")
    Image.new("RGB", (40, 40), "blue").save(photos / "tiny.png")
    out = tmp_path / "out"
    assert photo_batch.main([str(photos), "--out", str(out), "--weights", str(repository), *TINY]) == 0
    assert [path.name for path in out.iterdir()] == ["garden.png"]
    assert "skipped tiny.png" in capsys.readouterr().err


def post(port: int, body: dict[str, object]) -> tuple[int, str, bytes]:
    """Post a request to a local worker and return its status, content type and body."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    connection.request("POST", "/panorama", body=json.dumps(body), headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    answer = (response.status, response.getheader("Content-Type", ""), response.read())
    connection.close()
    return answer


@pytest.mark.usefixtures("tiny_recipes")
def test_the_service_answers_requests_one_after_another_with_one_loaded_model(repository: Path) -> None:
    """The service answers requests one after another with one loaded model, and a refusal is a 400."""
    pipeline = Iris360Pipeline.from_pretrained(repository, variant="fast", device="cpu")
    server = serve.make_server(pipeline, port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        port = server.server_port
        status, media, body = post(port, {"prompt": "a quiet lake", "seed": 1})
        assert (status, media, Image.open(io.BytesIO(body)).format) == (200, "image/jpeg", "JPEG")
        photo = io.BytesIO()
        Image.new("RGB", (300, 200), "red").save(photo, format="PNG")
        encoded = base64.b64encode(photo.getvalue()).decode()
        status, media, body = post(port, {"images": [encoded] * 5, "format": "png"})
        assert status == 400
        assert "at most 4" in json.loads(body)["error"]
        status, _, body = post(port, {"images": [encoded], "format": "png"})
        assert (status, Image.open(io.BytesIO(body)).format) == (200, "PNG")
        status, _, body = post(port, {"prompt": "a quiet lake", "cfg": 4.0})
        assert (status, json.loads(body)["error"].split(":")[0]) == (400, "unknown fields cfg")
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.usefixtures("tiny_recipes")
def test_the_low_memory_example_places_the_model_or_says_why_it_cannot(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The low-memory example places the model or says why it cannot."""
    flags = ["a quiet lake", "--weights", str(repository), *TINY]
    for placement in ("host", "tiled"):
        assert low_memory.main([*flags, "--placement", placement, "--out", str(tmp_path / f"{placement}.png")]) == 0
        assert (tmp_path / f"{placement}.png").exists()
    for placement in ("parked", "offload"):
        assert low_memory.main([*flags, "--placement", placement, "--out", str(tmp_path / "other.png")]) == 1
        assert "needs a CUDA card" in capsys.readouterr().err
    assert not (tmp_path / "other.png").exists()
