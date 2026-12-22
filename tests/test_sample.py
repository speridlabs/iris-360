"""The command line writes panoramas, reports refusals, and runs as a module."""

from __future__ import annotations

import runpy
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from PIL import Image

from iris360 import sample
from iris360.names import IDENTIFIER, REPOSITORY
from iris360.sample import build_parser, main, out_of_memory, placement

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.usefixtures("tiny_recipes")
def test_the_sample_writes_one_panorama_per_seed(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sample writes one panorama per seed."""
    photo = tmp_path / "front.png"
    Image.new("RGB", (300, 200), "green").save(photo)
    flags = ["--weights", str(repository), "--variant", "fast", "--device", "cpu"]
    status = main([*flags, "--image", str(photo), "--seed", "1", "2", "--out", str(tmp_path / "room.png")])
    assert status == 0
    printed = capsys.readouterr()
    assert printed.out.split() == [str(tmp_path / "room-1.png"), str(tmp_path / "room-2.png")]
    assert "conformed from 300 x 200" in printed.err


@pytest.mark.usefixtures("tiny_recipes")
def test_a_refusal_is_reported_without_a_traceback(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A refusal is reported without a traceback."""
    flags = ["--weights", str(repository), "--variant", "fast", "--device", "cpu"]
    status = main([*flags, "--steps", "4", "--prompt", "a lake", "--out", str(tmp_path / "lake.png")])
    assert status == 1
    assert "takes no other number of steps" in capsys.readouterr().err
    assert not (tmp_path / "lake.png").exists()


@pytest.mark.usefixtures("tiny_recipes")
def test_the_base_variant_takes_its_guidance_flags(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The base variant takes its guidance flags."""
    flags = ["--weights", str(repository), "--variant", "base", "--device", "cpu", "--steps", "1"]
    out = tmp_path / "canyon.png"
    assert main([*flags, "--cfg", "4.5", "--negative", "", "--prompt", "a canyon", "--out", str(out)]) == 0
    assert out.exists()
    assert capsys.readouterr().out.split() == [str(out)]
    assert main(["--weights", str(repository), "--device", "cpu", "--cfg", "4.5", "--prompt", "a canyon"]) == 1
    assert "variant 'base' (dev-base) takes both" in capsys.readouterr().err


def test_a_request_needs_a_prompt_or_an_image_and_a_published_variant() -> None:
    """A request needs a prompt or an image and a published variant."""
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--prompt", "a lake", "--variant", "nonexistent"])
    args = build_parser().parse_args(["--prompt", "a lake"])
    assert (args.variant, args.weights, args.device, args.seed, args.cfg) == ("dev", REPOSITORY, "auto", [0], None)


def test_the_module_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The module runs as a script."""
    monkeypatch.setattr(sys, "argv", ["sample", "--help"])
    monkeypatch.delitem(sys.modules, "iris360.sample")  # run the module afresh, as ``python -m`` does
    with pytest.raises(SystemExit) as exited:
        runpy.run_module("iris360.sample", run_name="__main__")
    assert exited.value.code == 0
    assert "--variant {dev,fast,base}" in capsys.readouterr().out


@pytest.mark.usefixtures("tiny_recipes")
def test_an_out_ending_in_jpg_writes_a_jpeg(repository: Path, tmp_path: Path) -> None:
    """An out ending in jpg writes a JPEG."""
    flags = ["--weights", str(repository), "--variant", "fast", "--device", "cpu", "--prompt", "a lake"]
    assert main([*flags, "--out", str(tmp_path / "lake.jpg")]) == 0
    assert Image.open(tmp_path / "lake.jpg").format == "JPEG"
    assert main([*flags, "--out", str(tmp_path / "lake.png"), "--quality", "80"]) == 1


@pytest.mark.usefixtures("tiny_recipes")
def test_the_memory_flags_reach_the_model_and_each_phase_is_reported(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The memory flags reach the model, each phase is reported on stderr, and --quiet keeps only warnings."""
    flags = ["--weights", str(repository), "--variant", "fast", "--device", "cpu", "--prompt", "a lake"]
    out = str(tmp_path / "lake.png")
    assert main([*flags, "--text-encoder-device", "cpu", "--tiled-decode", "--out", out]) == 0
    printed = capsys.readouterr()
    assert printed.out.split() == [out]
    phases = [
        "INFO weights: Iris-360-fast-int8/",
        "INFO placement: set by hand",
        "INFO transformer of Iris-360-fast",
        "INFO request: a prompt, ",
        "INFO encoded the text on cpu",
        "INFO step ",
        "INFO decoded ",
        ", tiled (",
    ]
    assert [line for line in phases if line not in printed.err] == []
    assert main([*flags, "--quiet", "--no-enhance", "--out", out]) == 0
    assert capsys.readouterr().err == ""


def test_the_flags_become_the_preset_the_python_api_loads() -> None:
    """The flags become the preset the Python API loads; offload goes to the card."""
    parser = build_parser()
    chosen = placement(parser.parse_args(["--prompt", "a", "--compile", "--precision", "bf16", "--variant", "fast"]))
    assert (chosen.model, chosen.compile, chosen.precision, chosen.offload) == ("dev-fast", True, "bf16", False)
    offload = placement(parser.parse_args(["--prompt", "a", "--offload", "--tiled-decode"]))
    assert (offload.device, offload.precision, offload.tiled_decode) == ("cuda", "auto", True)
    with pytest.raises(SystemExit):
        parser.parse_args(["--prompt", "a", "--precision", "mxfp8"])
    with pytest.raises(ValueError, match="compile needs the full-precision weights"):
        placement(parser.parse_args(["--prompt", "a", "--compile"]))


@pytest.mark.usefixtures("tiny_recipes")
def test_flags_that_cannot_go_together_or_cannot_run_here_are_refused(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flags that cannot go together stop the parser; an offload without a CUDA card is refused, writing nothing."""
    out = tmp_path / "lake.png"
    flags = ["--weights", str(repository), "--variant", "fast", "--prompt", "a lake", "--offload", "--out", str(out)]
    with pytest.raises(SystemExit):
        main([*flags, "--text-encoder-device", "cpu"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # the same refusal on a machine with a card
    assert main(flags) == 1
    assert "needs a CUDA card" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.usefixtures("tiny_recipes")
def test_out_of_memory_advice_comes_from_the_plan_and_never_repeats_the_flags(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The advice after running out of memory comes from the card's plan and never repeats what was tried."""
    flags = ["--weights", str(repository), "--variant", "fast", "--prompt", "a lake", "--offload", "--tiled-decode"]
    args = build_parser().parse_args(flags)
    for gib, advice in ((80.0, "without those flags it fits this card as"), (1.0, "this card has 1.0 GiB; a prompt")):
        card = SimpleNamespace(total_memory=int(gib * 2**30), name="a card")
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device, card=card: card)
        said = out_of_memory(args)
        assert said.startswith("in the placement --tiled-decode --offload set")
        assert advice in said
        assert "add --" not in said


def test_ctrl_c_ends_with_one_line_and_the_shell_s_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-C during a run ends with one line on stderr and status 130, not a traceback."""

    def stopped(*_arguments: object) -> list[Path]:
        raise KeyboardInterrupt

    monkeypatch.setattr(sample, "run", stopped)
    assert main(["--prompt", "a lake", "--variant", "fast", "--quiet"]) == sample.INTERRUPTED == 130
    assert capsys.readouterr().err == f"{IDENTIFIER}.sample: interrupted\n"
