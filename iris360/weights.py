"""Where a model's weights are: one repository holds the frozen parts once and a folder per variant.

The repository root holds the parts every variant shares: the text encoder (the whole Qwen3; the transformers read
three of its first 27 layers), the tokenizer, the autoencoder and the scheduler. Each variant folder holds what was
trained: the transformer's ``config.json``, its sharded safetensors with their index, and its capability record.
A local copy of the repository in the same layout works in place of its id.

The 8-bit copy of the transformers and the text encoder (`iris360.int8`) is published with the same layout; where it
lives in the repository is `STORAGE`'s choice, one line: a branch with the same folder names, or folders beside the
full-precision ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from iris360 import int8
from iris360.errors import IncompatibleWeightsError, InvalidRequestError
from iris360.names import REPOSITORY
from iris360.progress import LOG

BASE: Final = "black-forest-labs/FLUX.2-klein-base-9B"
"""The model the transformers were fine-tuned from; the frozen parts at the repository root are its own."""

BASE_REVISION: Final = "32773329fbe7e81a90ef971740e8ba4b0364ecf3"
"""The commit of the base model the frozen parts come from; every variant's capability record names it."""

ROOT_PARTS: Final = ("text_encoder", "tokenizer", "vae", "scheduler")
"""The folders at the repository root, shared by every variant."""

ENCODER: Final = "text_encoder"
"""The root folder of the text encoder: the shared part that has an 8-bit copy."""

SHARED: Final = tuple(part for part in ROOT_PARTS if part != ENCODER)
"""The shared parts every precision reads as they are: tokenizer, autoencoder and scheduler."""

type Stored = Literal["bf16", "int8"]
"""The weights read: the full-precision ones, or their 8-bit copy (one scale per output row)."""

STORED: Final[tuple[Stored, ...]] = ("bf16", "int8")


@dataclass(frozen=True, slots=True)
class Storage:
    """Where the weights of one precision are in the model repository.

    Attributes:
        revision: The branch or commit that holds them; None for the revision the package pins.
        suffix: What their folders add to the variant folder's and the text encoder's names.
        where: How to say it to someone whose copy lacks them.
    """

    revision: str | None
    suffix: str
    where: str


FULL: Final = Storage(None, "", "the default revision of the model repository")
INT8_BRANCH: Final = Storage(
    "int8",
    "",
    f"the branch int8 of the model repository (`hf download {REPOSITORY} --revision int8 --local-dir <dir>`)",
)
INT8_BESIDE: Final = Storage(None, "-int8", "the folders ending in -int8 of the model repository")

STORAGE: Final[dict[Stored, Storage]] = {"bf16": FULL, "int8": INT8_BESIDE}
"""Where each precision is published: the 8-bit copy in folders beside the full-precision ones, on the same revision.
Moving it to a branch with the same folder names is one line: ``"int8": INT8_BRANCH``."""


@dataclass(frozen=True, slots=True)
class HubParts:
    """The folders of a Hugging Face repository a variant's memory is priced from before any download.

    Attributes:
        repository: The repository id.
        revision: Commit, branch or tag; None for the default branch.
        transformer: The variant's transformer folder for the precision.
        vae: The autoencoder's folder.
    """

    repository: str
    revision: str | None
    transformer: str
    vae: str


REVISION: Final[str | None] = None  # RELEASE: the commit of the model repository the release was tested with.
"""The commit of the model repository this package loads by default; None loads the latest."""

ADVICE: Final = (
    "check the connection, log in with `hf auth login` if the repository is private to you, or give a local copy "
    f"of it (`hf download {REPOSITORY} --local-dir <folder>`)"
)


@dataclass(frozen=True, slots=True)
class WeightFolders:
    """The folders a model is loaded from: a repository root and one of its variant folders.

    Attributes:
        root: The repository root, holding `ROOT_PARTS`.
        transformer: The variant folder: ``config.json``, the safetensors shards and the capability record.
        encoder: The name of the text encoder's folder at the root.
    """

    root: Path
    transformer: Path
    encoder: str = ENCODER

    @property
    def text_encoder(self) -> Path:
        """The whole text encoder; only the layers the transformer reads are loaded."""
        return self.root / self.encoder

    @property
    def tokenizer(self) -> Path:
        """The tokenizer."""
        return self.root / "tokenizer"

    @property
    def vae(self) -> Path:
        """The autoencoder."""
        return self.root / "vae"

    @property
    def scheduler(self) -> Path:
        """The scheduler configuration."""
        return self.root / "scheduler"


def locate(weights: str | Path, folder: str, revision: str | None, precision: Stored = "bf16") -> WeightFolders:
    """Find a variant and the shared parts on this machine, downloading only those when given a repository id.

    Args:
        weights: A local copy of the model repository, or a Hugging Face repository id such as
            ``"speridlabs/iris-360"``.
        folder: The variant's folder in the repository.
        revision: Commit, branch or tag of the repository; None uses the one `STORAGE` names for the precision (the
            pinned `REVISION` for bfloat16). Ignored for a local copy.
        precision: ``"bf16"`` or ``"int8"``.

    Returns:
        The repository root, the variant folder and the text encoder's folder of that precision.

    Raises:
        IncompatibleWeightsError: The repository lacks the variant or a shared part, holds the other precision, or
            could not be fetched.
        InvalidRequestError: The precision is not one of `STORED`.
    """
    if precision not in STORED:
        msg = f"the weights are read in 'bf16' or 'int8', not {precision!r}"
        raise InvalidRequestError(msg)
    storage = STORAGE[precision]
    parts = (folder + storage.suffix, ENCODER + storage.suffix)
    path = Path(weights).expanduser()
    if path.is_dir():
        return checked(path, parts, precision, source=str(path))
    name = str(weights)
    if name.count("/") != 1 or path.exists():
        msg = f"{name} is neither a folder nor a Hugging Face repository id"
        raise IncompatibleWeightsError(msg)
    revision = revision or storage.revision or REVISION
    patterns = [f"{part}/*" for part in (*parts, *SHARED)]
    root = download(name, revision=revision, patterns=patterns)
    return checked(root, parts, precision, source=f"{name} at {revision or 'main'}")


def checked(root: Path, parts: tuple[str, str], precision: Stored, *, source: str) -> WeightFolders:
    """Refuse a repository copy that lacks a folder, or whose weights are of the other precision.

    Args:
        root: The repository root.
        parts: The variant's folder and the text encoder's folder of this precision.
        precision: The precision asked for.
        source: How to name the repository in the message.

    Returns:
        The repository root, the variant folder and the text encoder's folder.

    Raises:
        IncompatibleWeightsError: A folder is missing, or holds the other precision; the message says where the asked
            one is.
    """
    folder, encoder = parts
    missing = [f"{name}/" for name in (folder, encoder, *SHARED) if not (root / name).is_dir()]
    if missing:
        msg = (
            f"{source} lacks {', '.join(missing)}: a model repository holds {', '.join(ROOT_PARTS)} at its root "
            f"and one folder per variant; the {precision} weights are in {STORAGE[precision].where}"
        )
        raise IncompatibleWeightsError(msg)
    for part in parts:
        eight = int8.stored(root / part)
        if eight and precision == "bf16":
            msg = f"{source} holds 8-bit weights in {part}/: load them with precision='int8'"
            raise IncompatibleWeightsError(msg)
        if not eight and precision == "int8":
            msg = f"{source} holds no 8-bit weights in {part}/: they are in {STORAGE['int8'].where}"
            raise IncompatibleWeightsError(msg)
    LOG.info("weights: %s/ and the shared parts of %s (%s)", folder, source, precision)
    return WeightFolders(root, root / folder, encoder)


def hub_parts(weights: str | Path, folder: str, revision: str | None, precision: Stored) -> HubParts | None:
    """Name what `locate` would download for a variant from a Hugging Face repository, without downloading it.

    Args:
        weights: A local copy of the model repository, or a repository id.
        folder: The variant's folder in the repository.
        revision: Commit, branch or tag; None uses the one `STORAGE` names for the precision.
        precision: ``"bf16"`` or ``"int8"``.

    Returns:
        The repository, its revision and the transformer's and autoencoder's folders; None for a local copy or a name
        that is not a repository id.
    """
    path = Path(weights).expanduser()
    name = str(weights)
    if path.is_dir() or path.exists() or name.count("/") != 1 or precision not in STORED:
        return None
    storage = STORAGE[precision]
    return HubParts(name, revision or storage.revision or REVISION, folder + storage.suffix, "vae")


def hub_bytes(parts: HubParts) -> tuple[int, int] | None:
    """Return the bytes of the transformer's and the autoencoder's safetensors files, from the Hub's list of files.

    Nothing is downloaded.

    Args:
        parts: What `hub_parts` named.

    Returns:
        The transformer's and the autoencoder's bytes, or None when the list cannot be read (the download says why).
    """
    # the Hub client and its transport (httpx, which the client requires) are needed only to fetch weights
    import httpx  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    sizes: list[int] = []
    try:
        for folder in (parts.transformer, parts.vae):
            files = HfApi().list_repo_tree(parts.repository, path_in_repo=folder, revision=parts.revision)
            sizes.append(sum(getattr(item, "size", 0) or 0 for item in files if item.path.endswith(".safetensors")))
    except (OSError, ValueError, httpx.HTTPError) as error:
        LOG.debug("could not list %s before downloading it: %s", parts.repository, error)
        return None
    return sizes[0], sizes[1]


def download(repository: str, *, revision: str | None, patterns: list[str]) -> Path:
    """Download the files of a repository that match `patterns`, or find them in the Hugging Face cache.

    Args:
        repository: The repository id.
        revision: Commit, branch or tag; None for the default branch.
        patterns: The files to fetch, as ``allow_patterns`` of ``huggingface_hub.snapshot_download``.

    Returns:
        The snapshot folder.

    Raises:
        IncompatibleWeightsError: The files could not be fetched (no access, no network, no such revision).
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415  only downloads need the Hub client

    try:
        return Path(snapshot_download(repository, revision=revision, allow_patterns=patterns))
    except (OSError, ValueError) as error:
        msg = f"could not fetch {repository} at {revision or 'main'} ({type(error).__name__}: {error}); {ADVICE}"
        raise IncompatibleWeightsError(msg) from error
