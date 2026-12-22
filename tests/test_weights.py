"""One self-contained repository: the shared parts at its root, one folder per variant, nothing read elsewhere."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import huggingface_hub
import pytest
import torch
from huggingface_hub.errors import RepositoryNotFoundError

from iris360.capabilities import FILE
from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.model import DevDistilled, DevFast
from iris360.names import REPOSITORY, VARIANTS
from iris360.utils.loading import stored_bytes
from iris360.weights import ROOT_PARTS, locate
from tests.hub import fake_hub
from tests.tiny import TINY_DISTILLED, TINY_FAST, capabilities, relinked

if TYPE_CHECKING:
    from pathlib import Path


def test_the_repository_holds_the_shared_parts_once_and_only_the_transformer_in_each_variant(repository: Path) -> None:
    """The repository holds the shared parts once and only the transformer in each variant."""
    assert all((repository / part).is_dir() for part in ROOT_PARTS)
    for item in VARIANTS.values():
        files = {path.name for path in (repository / item.folder).iterdir()}
        assert {"config.json", FILE} <= files
        assert all(name in {"config.json", FILE} or ".safetensors" in name for name in files), files


def test_a_local_copy_names_the_root_and_the_variant_folder(repository: Path) -> None:
    """A local copy names the root and the variant folder."""
    folders = locate(repository, VARIANTS["fast"].folder, None)
    assert folders.root == repository
    assert folders.transformer == repository / "Iris-360-fast"
    assert folders.text_encoder == repository / "text_encoder"
    assert folders.scheduler == repository / "scheduler"


def test_a_copy_without_a_shared_part_or_the_variant_is_refused(repository: Path, tmp_path: Path) -> None:
    """A copy without a shared part or the variant is refused."""
    partial = tmp_path / "partial"
    shutil.copytree(repository / "tokenizer", partial / "tokenizer")
    with pytest.raises(IncompatibleWeightsError, match="lacks Iris-360-dev/, text_encoder/, vae/, scheduler/"):
        locate(partial, VARIANTS["dev"].folder, None)


def test_a_repository_id_downloads_the_variant_folder_and_the_shared_parts_only(
    monkeypatch: pytest.MonkeyPatch, repository: Path
) -> None:
    """A repository id downloads the variant folder and the shared parts only."""
    calls = fake_hub(monkeypatch, {REPOSITORY: repository})
    folders = locate(REPOSITORY, VARIANTS["dev"].folder, "abc123")
    expected = ["Iris-360-dev/*", "text_encoder/*", "tokenizer/*", "vae/*", "scheduler/*"]
    assert folders.transformer == repository / "Iris-360-dev"
    assert calls == [(REPOSITORY, "abc123", expected)]


def test_a_failed_download_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed download says what to do."""

    def missing(*_args: object, **_kwargs: object) -> str:
        response = httpx.Response(404, request=httpx.Request("GET", f"https://huggingface.co/{REPOSITORY}"))
        msg = "Repository not found."
        raise RepositoryNotFoundError(msg, response=response)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    with pytest.raises(IncompatibleWeightsError) as refused:
        DevFast(device="cpu", recipe=TINY_FAST)
    message = str(refused.value)
    assert "RepositoryNotFoundError" in message
    assert "`hf auth login`" in message
    assert "--local-dir" in message


def test_weights_made_for_other_frozen_parts_are_refused(repository: Path, tmp_path: Path) -> None:
    """Weights made for other frozen parts are refused."""
    other = tmp_path / "other-dev"
    other.mkdir()
    shutil.copy(repository / "Iris-360-dev" / "config.json", other)
    (other / FILE).write_text(json.dumps({**capabilities("distilled"), "base_revision": "f" * 40}))
    mixed = relinked(tmp_path / "mixed", repository, {"Iris-360-dev": str(other)})
    with pytest.raises(IncompatibleWeightsError, match=r"other frozen parts \(commit ffff"):
        DevDistilled(mixed, device="cpu", recipe=TINY_DISTILLED, precision="bf16")


def test_a_model_loads_from_the_repository_id(monkeypatch: pytest.MonkeyPatch, repository: Path) -> None:
    """A model loads from the repository id."""
    calls = fake_hub(monkeypatch, {REPOSITORY: repository})
    model = DevFast(device="cpu", recipe=TINY_FAST)
    assert len(calls) == 1
    assert calls[0][2][0] == "Iris-360-fast-int8/*"
    assert model.capabilities.few_step is not None
    assert tuple(model("a lake", seed=1).rgb.shape) == (512, 1024, 3)


def test_a_missing_shard_is_named_as_missing(tmp_path: Path) -> None:
    """A missing shard is named as missing, not as an unreadable one."""
    with pytest.raises(IncompatibleWeightsError, match="is missing: the copy of the model repository is incomplete"):
        stored_bytes(tmp_path / "text_encoder" / "model.safetensors")


class Listing:
    """A stand-in for the Hub's file list: each folder holds one shard of the given bytes."""

    def __init__(self, sizes: dict[str, int]) -> None:
        """Initialize with each folder's bytes."""
        self.sizes = sizes

    def __call__(self) -> Listing:
        """Stand in for ``HfApi()``."""
        return self

    def list_repo_tree(self, repository: str, *, path_in_repo: str, revision: str | None) -> list[SimpleNamespace]:
        """List one shard and one config of a folder."""
        assert (repository, revision) == (REPOSITORY, None)
        size = self.sizes[path_in_repo]
        return [SimpleNamespace(path=f"{path_in_repo}/model.safetensors", size=size), SimpleNamespace(path="x.json")]


def test_a_card_too_small_is_refused_before_anything_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A card too small for the full transformer is refused from the Hub's file list; the 8-bit one goes on to load."""
    gib = 2**30
    sizes = {"Iris-360-fast": 18 * gib, "Iris-360-fast-int8": 9 * gib, "vae": gib // 6}
    monkeypatch.setattr(huggingface_hub, "HfApi", Listing(sizes))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _card: SimpleNamespace(total_memory=16 * 10**9))
    downloads = fake_hub(monkeypatch, {})
    with pytest.raises(InvalidRequestError, match="refused before downloading it; the 8-bit weights of dev and fast"):
        DevFast(REPOSITORY, recipe=TINY_FAST, precision="bf16")
    assert downloads == []
    with pytest.raises(KeyError):  # past the check, the stand-in Hub has no snapshot to give
        DevFast(REPOSITORY, recipe=TINY_FAST, precision="int8")
    assert [call[0] for call in downloads] == [REPOSITORY]
