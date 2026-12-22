"""The text encoder: Qwen3 cut after its deepest read layer, three hidden states stacked per token.

The same language model can also be loaded whole (``writes=True``) so that it writes text for the prompt enhancer
(`iris360.text.enhancer`); the encoder then reads the whole model's first layers, which are held once.

The chat framing, tokenization and stacking are adapted from the FLUX.2 [klein] pipeline of diffusers (Copyright 2025
Black Forest Labs and The HuggingFace Team, Apache License 2.0) and reproduce it bit for bit (``tests/test_parity.py``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import TYPE_CHECKING, Final, cast, override

import torch
import transformers
from torch import nn
from transformers import PreTrainedModel
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

from iris360 import int8
from iris360.component import Component
from iris360.diffusion.conditioning import TextTokens
from iris360.errors import IncompatibleWeightsError
from iris360.utils.cache import Cache
from iris360.utils.latents import text_ids
from iris360.utils.loading import materialized, read, stored_bytes, tensor_names

if TYPE_CHECKING:
    from pathlib import Path

MAX_TOKENS: Final = 512
"""Tokens the encoder reads, chat framing and template included (about 330 English words of caption)."""

TAPS: Final = (9, 18, 27)
"""The decoder layers whose hidden states condition the transformer."""

INDEX: Final = "model.safetensors.index.json"
LAYER: Final = re.compile(r"layers\.(\d+)\.")


class TextEncoder(Component[str, TextTokens]):
    """Encode a text into the transformer's conditioning; repeated texts come from a cache.

    Only the layers up to the deepest tap are read, and the final norm is replaced by the identity, so the deepest
    tap is read before any normalization, as the transformer expects. One text is encoded per call: batching texts
    changes the bfloat16 results.

    Args:
        encoder: The base model's ``text_encoder`` folder: the whole Qwen3 or, without `writes`, a copy cut after the
            deepest tap.
        tokenizer: The base model's ``tokenizer`` folder.
        device: Device the encoder is loaded onto.
        writes: Also load the layers after the deepest tap, the final norm and the output head, as `language`, a
            language model that writes text. The encoder reads its first layers: nothing is held twice, and the
            encodings are the same as without it.

    Attributes:
        model: The cut backbone the encoder runs.
        language: The whole language model sharing the backbone's layers, or None without `writes`.
    """

    def __init__(self, encoder: Path, tokenizer: Path, *, device: torch.device, writes: bool = False) -> None:
        """Initialize; the class docstring describes the arguments."""
        super().__init__()
        self.language: PreTrainedModel | None = None
        if writes:
            self.language = self.whole(encoder, device=device)
            self.model = cut(self.language, layers=max(TAPS))
        else:
            self.model = self.backbone(encoder, layers=max(TAPS), device=device)
        self.tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer)
        self.cache = Cache()

    @property
    def width(self) -> int:
        """Width of the stacked hidden states: three times the hidden size."""
        return len(TAPS) * int(self.model.config.hidden_size)

    @override
    def forward(self, x: str) -> TextTokens:
        """Encode one text.

        Args:
            x: The full text the transformer is conditioned on (template included).

        Returns:
            (1, 512, 3 * hidden size) stacked hidden states and their position ids.
        """
        key = hashlib.sha256(x.encode()).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            return TextTokens(*cached)
        ids, mask = self.tokenize(x)
        output = self.model(
            input_ids=ids.to(self.device),
            attention_mask=mask.to(self.device),
            output_hidden_states=True,
            use_cache=False,
        )
        stacked = torch.stack([output.hidden_states[tap] for tap in TAPS], dim=1)
        embeds = stacked.permute(0, 2, 1, 3).reshape(1, MAX_TOKENS, -1)
        tokens = TextTokens(embeds, text_ids(MAX_TOKENS).to(self.device))
        self.cache.put(key, (tokens.embeds, tokens.ids))
        return tokens

    def tokenize(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the padded token ids and attention mask of a text in its chat framing."""
        inputs = self.tokenizer(
            self.chat(text), return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_TOKENS
        )
        return inputs["input_ids"], inputs["attention_mask"]

    def count(self, text: str) -> int:
        """Return how many tokens a text takes in its chat framing."""
        return len(self.tokenizer(self.chat(text))["input_ids"])

    def chat(self, text: str) -> str:
        """Frame a text as the single user turn of a chat, without thinking, as the transformer expects."""
        return cast(
            "str",
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
        )

    @staticmethod
    def backbone(folder: Path, *, layers: int, device: torch.device) -> PreTrainedModel:
        """Load the first `layers` decoder layers of the encoder with the final norm removed.

        Args:
            folder: The ``text_encoder`` folder.
            layers: Decoder layers to load.
            device: Device the weights are read onto.

        Returns:
            The cut encoder in bfloat16 (its 8-bit layers as stored, for a folder of 8-bit weights), evaluation mode,
            gradients off.

        Raises:
            IncompatibleWeightsError: The folder is not an encoder with at least `layers` layers, or its 8-bit format
                is not consistent.
        """
        config = transformers.AutoConfig.from_pretrained(folder)
        config.num_hidden_layers = layers
        if getattr(config, "layer_types", None):
            config.layer_types = list(config.layer_types)[:layers]
        with torch.device("meta"):
            model = transformers.AutoModel.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
        if not isinstance(model, PreTrainedModel):
            msg = f"{folder} is not a text backbone"
            raise IncompatibleWeightsError(msg)
        # transformers replaces the last hidden state with the normalized output; the identity keeps it raw.
        model.norm = nn.Identity()
        model.requires_grad_(False)
        prefix, kept = TextEncoder.kept_tensors(folder, layers)
        eight = int8.prepare(model, folder, tensor_names(folder), prefix=prefix)
        stored = read(folder, device, keep=kept.__contains__)
        state = {
            key[len(prefix) :]: int8.loaded(key[len(prefix) :], tensor, torch.bfloat16, eight)
            for key, tensor in stored.items()
        }
        try:
            model.load_state_dict(state, strict=True, assign=True)
        except RuntimeError as error:
            msg = f"{folder} does not hold a {layers}-layer encoder: {error}"
            raise IncompatibleWeightsError(msg) from error
        model.rotary_emb = type(model.rotary_emb)(config).to(device)
        if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
            msg = f"{folder} left encoder tensors uninitialised"
            raise IncompatibleWeightsError(msg)
        model.eval()
        return model

    @staticmethod
    def whole(folder: Path, *, device: torch.device) -> PreTrainedModel:
        """Load the whole language model of a ``text_encoder`` folder: every layer, the final norm and the head.

        Args:
            folder: The ``text_encoder`` folder, holding the whole Qwen3.
            device: Device the weights are read onto.

        Returns:
            The language model in bfloat16 (its 8-bit layers as stored), evaluation mode, gradients off.

        Raises:
            IncompatibleWeightsError: The folder does not hold a whole language model, or its 8-bit format is not
                consistent.
        """
        config = transformers.AutoConfig.from_pretrained(folder)
        with torch.device("meta"):
            model = transformers.AutoModelForCausalLM.from_config(
                config, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        if not isinstance(model, PreTrainedModel):
            msg = f"{folder} is not a language model"
            raise IncompatibleWeightsError(msg)
        model.requires_grad_(False)
        eight = int8.prepare(model, folder, tensor_names(folder))
        state = {key: int8.loaded(key, tensor, torch.bfloat16, eight) for key, tensor in read(folder, device).items()}
        try:
            model.load_state_dict(state, strict=True, assign=True)
        except RuntimeError as error:
            msg = f"{folder} does not hold a whole language model with its output head: {error}"
            raise IncompatibleWeightsError(msg) from error
        decoder = model.get_submodule("model")
        decoder.rotary_emb = type(decoder.rotary_emb)(config).to(device)
        materialized(model, folder)
        model.eval()
        return model

    @staticmethod
    def loaded_bytes(folder: Path, *, layers: int = max(TAPS), writes: bool = False) -> int:
        """Return the bytes the encoder takes in memory, read from the shard headers alone.

        Args:
            folder: The ``text_encoder`` folder.
            layers: Decoder layers of the cut encoder.
            writes: Count the whole language model instead (`TextEncoder` with ``writes=True``).

        Returns:
            The bytes.
        """
        index = safetensors_index(folder)
        kept = index if writes else TextEncoder.kept_tensors(folder, layers)[1]
        sizes: dict[str, int] = {}
        for shard in set(kept.values()):
            sizes.update(stored_bytes(folder / shard))
        return sum(sizes[name] for name in kept)

    @staticmethod
    def kept_tensors(folder: Path, layers: int) -> tuple[str, dict[str, str]]:
        """Return the tensor-name prefix of the language model and the tensors the cut encoder loads.

        Args:
            folder: The ``text_encoder`` folder.
            layers: Decoder layers to load.

        Returns:
            The prefix and a map from each kept tensor's name to its shard.

        Raises:
            IncompatibleWeightsError: The folder has no decoder layers.
        """
        index = safetensors_index(folder)
        key = next((name for name in index if LAYER.search(name)), None)
        if key is None:
            msg = f"{folder} has no decoder layers"
            raise IncompatibleWeightsError(msg)
        prefix = key[: key.index("layers.")]

        def kept(name: str) -> bool:
            match = LAYER.match(name)
            return int(match.group(1)) < layers if match else name.startswith("embed_tokens.")

        return prefix, {name: shard for name, shard in index.items() if kept(name[len(prefix) :])}


def safetensors_index(folder: Path) -> dict[str, str]:
    """Return each tensor of a ``text_encoder`` folder and the shard that holds it."""
    if (folder / INDEX).exists():
        index: dict[str, str] = json.loads((folder / INDEX).read_text())["weight_map"]
        return index
    return dict.fromkeys(stored_bytes(folder / "model.safetensors"), "model.safetensors")


def cut(language: PreTrainedModel, *, layers: int) -> PreTrainedModel:
    """Return the encoder's backbone as a view of a whole language model: its first layers, without the final norm.

    The view holds the language model's own embedding, layers and rotary embedding, so no weight is held twice, and it
    computes what `TextEncoder.backbone` loads for the same layers.

    Args:
        language: The whole language model (`TextEncoder.whole`).
        layers: Decoder layers the view runs.

    Returns:
        The backbone, evaluation mode, gradients off.
    """
    decoder = language.get_submodule("model")
    config = copy.deepcopy(language.config)
    config.num_hidden_layers = layers
    if getattr(config, "layer_types", None):
        config.layer_types = list(config.layer_types)[:layers]
    with torch.device("meta"):
        view = transformers.AutoModel.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    view.embed_tokens = decoder.embed_tokens
    stack = cast("nn.ModuleList", decoder.get_submodule("layers"))
    view.layers = nn.ModuleList(list(stack)[:layers])
    view.rotary_emb = decoder.rotary_emb
    # As in `TextEncoder.backbone`: the deepest tap is read before any normalization.
    view.norm = nn.Identity()
    view.requires_grad_(False)
    return cast("PreTrainedModel", view.eval())
