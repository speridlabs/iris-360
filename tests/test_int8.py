"""8-bit weights: the conversion's error, strict loading where the files decide, parity with bfloat16, refusals."""

from __future__ import annotations

import json
import math
import shutil
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import load_file, save_file

from iris360 import int8, weights
from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.int8 import MARKER, ScaledLinear, converts, relative_error, store_rows
from iris360.model import DevBase, DevFast
from iris360.names import REPOSITORY, VARIANTS
from iris360.precision import INT8, Choice, choose
from iris360.sample import main
from iris360.utils.loading import safetensors_map
from tests.hub import fake_hub
from tests.tiny import TINY_BASE, TINY_FAST, build_int8_repository, relinked

if TYPE_CHECKING:
    from pathlib import Path

FAST = VARIANTS["fast"].folder
FAST8 = f"{FAST}-int8"


def test_a_row_is_stored_within_half_its_scale_and_its_scale_is_exact_in_bfloat16() -> None:
    """A row is stored within half its scale, and its scale is exact in bfloat16."""
    torch.manual_seed(0)
    weight = torch.randn(64, 256) * torch.logspace(-3, 1, 64)[:, None]
    stored, scale = store_rows(weight)
    assert stored.dtype == torch.int8
    assert int(stored.abs().max()) <= int8.TOP
    assert torch.equal(scale.bfloat16().float(), scale)
    assert bool(((stored.float() * scale[:, None] - weight).abs() <= scale[:, None] / 2 + 1e-7).all())
    assert relative_error(weight, stored, scale) < 0.012


def test_only_large_matrices_outside_the_kept_names_are_converted() -> None:
    """Only large matrices outside the kept names are converted."""
    assert converts("transformer_blocks.0.ff.linear_in.weight", (2048, 1024))
    assert not converts("x_embedder.weight", (2048, 1024))
    assert not converts("transformer_blocks.0.norm1.linear.weight", (2048, 1024))
    assert not converts("transformer_blocks.0.ff.linear_in.bias", (2048, 1024))
    assert not converts("transformer_blocks.0.ff.linear_in.weight", (16, 16))


def test_the_files_decide_which_layers_load_in_8_bits(fast8: DevFast, int8_repository: Path) -> None:
    """The files decide which layers load in 8 bits: the transformer, the whole language model and its cut view."""
    marker = json.loads((int8_repository / FAST8 / MARKER).read_text())
    layers = [module for module in fast8.denoiser.transformer.modules() if isinstance(module, ScaledLinear)]
    assert len(layers) == marker["converted"] > 0
    assert all(layer.weight.dtype == torch.int8 for layer in layers)
    converted = json.loads((int8_repository / "text_encoder-int8" / MARKER).read_text())["converted"]
    whole = [module for module in fast8.text_encoder.modules() if isinstance(module, ScaledLinear)]
    cut = [module for module in fast8.text_encoder.model.modules() if isinstance(module, ScaledLinear)]
    assert len(whole) == converted
    assert 0 < len(cut) < converted
    assert fast8.stored == "int8"
    assert fast8.precision.reason.startswith("8-bit weights")


def test_8_bit_panoramas_stay_close_to_bfloat16(fast: DevFast, fast8: DevFast) -> None:
    """8-bit panoramas stay close to bfloat16: far closer than another seed."""
    full, eight, other = (
        fast("a quiet lake", seed=3).rgb,
        fast8("a quiet lake", seed=3).rgb,
        fast("a quiet lake", seed=4),
    )
    error = float(((full - eight) ** 2).mean())
    assert 10 * math.log10(1 / error) > 40
    assert float((full - eight).abs().mean()) < float((full - other.rgb).abs().mean()) / 50


def test_the_widened_weight_is_read_from_the_headers(int8_repository: Path) -> None:
    """The widest 8-bit weight is read from the headers: twice its bytes, and nothing for bfloat16 weights."""
    folder = int8_repository / FAST8
    tensors = {name: tensor for shard in folder.glob("*.safetensors") for name, tensor in load_file(shard).items()}
    largest = max(tensor.numel() for tensor in tensors.values() if tensor.dtype == torch.int8)
    assert int8.widest(folder) == 2 * largest
    assert int8.widest(int8_repository / "vae") == 0


def test_compile_refuses_the_8_bit_weights_and_names_the_precision_that_compiles(fast8: DevFast) -> None:
    """compile() refuses the 8-bit weights before any work, naming the precision that compiles."""
    with pytest.raises(InvalidRequestError, match=r"load precision='bf16' to compile"):
        fast8.compile(backend="aot_eager")
    assert not fast8.denoiser.compiled


def test_auto_reads_the_8_bit_weights_where_published_and_two_precisions_are_named() -> None:
    """precision='auto' reads the 8-bit weights where published, full ones otherwise; int8 and bf16 name one each."""
    assert choose("auto", int8=True) == Choice("int8", f"{INT8} (precision='auto')")
    assert choose("auto", int8=False).stored == "bf16"
    assert choose("int8", int8=True) == Choice("int8", INT8)
    assert choose("bf16", int8=True) == Choice("bf16", "bf16 (precision='bf16')")


def test_each_precision_refuses_the_other_s_files_and_says_where_its_own_are(
    full_repository: Path, int8_repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each precision refuses the other's files and says where its own are; base has no 8-bit weights."""
    with pytest.raises(IncompatibleWeightsError, match=r"lacks Iris-360-fast-int8/, text_encoder-int8/: .* -int8"):
        DevFast(full_repository, device="cpu", recipe=TINY_FAST)
    with pytest.raises(IncompatibleWeightsError, match="published for dev, fast, not for base"):
        DevBase(int8_repository, device="cpu", recipe=TINY_BASE, precision="int8")
    with pytest.raises(InvalidRequestError, match="precision is one of auto, int8, bf16"):
        DevFast(int8_repository, device="cpu", recipe=TINY_FAST, precision="mxfp8")  # type: ignore[arg-type]
    monkeypatch.setitem(weights.STORAGE, "int8", weights.INT8_BRANCH)
    branch = build_int8_repository(tmp_path / "branch", full_repository)
    with pytest.raises(IncompatibleWeightsError, match="holds 8-bit weights in Iris-360-fast/: load them with"):
        DevFast(branch, device="cpu", recipe=TINY_FAST, precision="bf16")
    assert DevFast(branch, device="cpu", recipe=TINY_FAST).stored == "int8"


def test_the_default_weights_are_8_bit_where_published_and_shared_parts_take_one_precision(
    int8_repository: Path, fast: DevFast
) -> None:
    """The default is the 8-bit weights (full precision for base), and models share parts only in one precision."""
    assert DevFast(int8_repository, device="cpu", recipe=TINY_FAST).stored == "int8"
    assert DevBase(int8_repository, device="cpu", recipe=TINY_BASE).stored == "bf16"
    with pytest.raises(InvalidRequestError, match="same precision"):
        DevFast(int8_repository, device="cpu", recipe=TINY_FAST, precision="int8", share=fast)


def damaged(tmp_path: Path, int8_repository: Path, damage: str) -> Path:
    """Copy the 8-bit fast folder, damage it one way, and return a repository that uses it."""
    folder = tmp_path / "damaged"
    shutil.copytree(int8_repository / FAST8, folder)
    marker = json.loads((folder / MARKER).read_text())
    if damage == "no marker":
        (folder / MARKER).unlink()
    elif damage in {"count", "format"}:
        marker.update({"converted": marker["converted"] + 1} if damage == "count" else {"element": "fp8"})
        (folder / MARKER).write_text(json.dumps(marker))
    else:
        name = next(name.removesuffix("_scale") for name in safetensors_map(folder) if name.endswith(".weight_scale"))
        shard = folder / safetensors_map(folder)[name]
        tensors = load_file(shard)
        tensors[name] = tensors[name].to(torch.bfloat16)
        save_file(tensors, str(shard))
    return relinked(tmp_path / "repository", int8_repository, {FAST8: str(folder)})


@pytest.mark.parametrize(
    ("damage", "refusal"),
    [
        ("no marker", "holds no 8-bit weights in Iris-360-fast-int8/"),
        ("count", "lists 18 8-bit weights and the folder holds 17"),
        ("format", "this package reads"),
        ("dtype", "is stored as torch.bfloat16, not int8"),
    ],
)
def test_a_folder_whose_marker_and_tensors_disagree_is_refused(
    damage: str, refusal: str, tmp_path: Path, int8_repository: Path
) -> None:
    """A folder whose marker and tensors disagree is refused."""
    with pytest.raises(IncompatibleWeightsError, match=refusal):
        DevFast(damaged(tmp_path, int8_repository, damage), device="cpu", recipe=TINY_FAST, precision="int8")


def test_scales_without_a_marker_are_refused_by_the_loader(tmp_path: Path, int8_repository: Path) -> None:
    """Scales without a marker are refused by the loader itself, whatever the layout check said."""
    folder = tmp_path / "fast"
    shutil.copytree(int8_repository / FAST8, folder)
    (folder / MARKER).unlink()
    with pytest.raises(IncompatibleWeightsError, match=r"holds row scales but no weights8\.json"):
        int8.check_marker(folder, scaled=17)


def test_the_8_bit_copy_is_fetched_beside_the_full_weights_or_from_a_branch_with_one_line(
    monkeypatch: pytest.MonkeyPatch, full_repository: Path, int8_repository: Path, tmp_path: Path
) -> None:
    """The 8-bit copy is fetched from folders beside the full weights, or from a branch once `STORAGE` says so."""
    shared = ["tokenizer/*", "vae/*", "scheduler/*"]
    calls = fake_hub(monkeypatch, {REPOSITORY: int8_repository})
    folders = weights.locate(REPOSITORY, FAST, None, "int8")
    assert (folders.transformer.name, folders.text_encoder.name) == (FAST8, "text_encoder-int8")
    assert calls == [(REPOSITORY, weights.REVISION, [f"{FAST}-int8/*", "text_encoder-int8/*", *shared])]
    assert weights.locate(int8_repository, FAST, None).transformer.name == FAST
    monkeypatch.setitem(weights.STORAGE, "int8", weights.INT8_BRANCH)
    branch = build_int8_repository(tmp_path / "branch", full_repository)
    calls = fake_hub(monkeypatch, {REPOSITORY: branch})
    assert weights.locate(REPOSITORY, FAST, None, "int8").transformer == branch / FAST
    assert calls == [(REPOSITORY, "int8", [f"{FAST}/*", "text_encoder/*", *shared])]


@pytest.mark.usefixtures("tiny_recipes")
def test_the_command_line_loads_8_bit_weights(
    int8_repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command line loads 8-bit weights and says so."""
    out = str(tmp_path / "lake.png")
    flags = ["--weights", str(int8_repository), "--variant", "fast", "--device", "cpu", "--prompt", "a quiet lake"]
    assert main([*flags, "--precision", "int8", "--out", out]) == 0
    assert "INFO precision: 8-bit weights" in capsys.readouterr().err
    base = ["--weights", str(int8_repository), "--variant", "base", "--device", "cpu", "--prompt", "a quiet lake"]
    assert main([*base, "--precision", "int8", "--steps", "1", "--out", out]) == 1
    assert "published for dev, fast, not for base" in capsys.readouterr().err
