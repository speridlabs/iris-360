"""Tiny weights in the published layout, built from the real model classes with toy sizes.

A tiny repository holds, as the model repository does, the shared parts at its root (the whole text encoder,
tokenizer, autoencoder and scheduler) and one variant folder per published variant (the transformer and its
capability record). The tests run the real loading, encoding, sampling and decoding code on it on the CPU, without
network access and without the published weights.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForCausalLM, Qwen3Config
from transformers.convert_slow_tokenizer import bytes_to_unicode
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

from iris360 import int8
from iris360.capabilities import FILE, SCHEMA
from iris360.names import DEV_BASE, DEV_DISTILLED, DEV_FAST, PUBLISHED
from iris360.recipe import DEV_BASE_RECIPE, DEV_DISTILLED_RECIPE, DEV_FAST_RECIPE, REFERENCE_SHIFT
from iris360.weights import BASE, BASE_REVISION

if TYPE_CHECKING:
    from pathlib import Path

    from iris360.names import ModelName
    from iris360.recipe import Recipe

WIDTH = 1024
HIDDEN = 24
HEAD_DIM = 8
SHAPES = ((128, 128), (192, 128), (128, 192))
TEXT_NODES = [0, 6, 12, 19, 28, 37, 44, 48]
IMAGE_NODES = [0, 1, 2, 4, 7, 13, 33, 45]
SCHEDULER = {
    "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256, "base_shift": 0.5,
    "invert_sigmas": False, "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000,
    "shift": 3.0, "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
    "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}  # fmt: skip
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and "
    "enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


def tiny(recipe: Recipe) -> Recipe:
    """The recipe at the tiny packages' width and photograph shapes."""
    return replace(
        recipe, width=WIDTH, widths=(WIDTH,), mu={WIDTH: 3.0}, view_mu={WIDTH: REFERENCE_SHIFT}, view_shapes=SHAPES
    )


TINY_BASE = tiny(DEV_BASE_RECIPE)
TINY_DISTILLED = tiny(DEV_DISTILLED_RECIPE)
TINY_FAST = tiny(DEV_FAST_RECIPE)

KINDS: dict[ModelName, str] = {DEV_BASE: "base", DEV_DISTILLED: "distilled", DEV_FAST: "fast"}
"""The kind of capability record each model's weights carry."""


def capabilities(kind: str) -> dict[str, object]:
    """The public capability record of a tiny package: ``base``, ``distilled`` or ``fast``."""
    record: dict[str, object] = {
        "schema_version": SCHEMA,
        "base_model": BASE,
        "base_revision": BASE_REVISION,
        "maximum_reference_images": 4,
    }
    if kind in ("distilled", "fast"):
        record["guidance_distillation"] = {
            "calls": 50,
            "width": WIDTH,
            "text_flow_shift": 3.0,
            "image_flow_shift": REFERENCE_SHIFT,
        }
    if kind == "fast":
        record["few_step"] = {
            "calls": 8,
            "schedule_steps": 50,
            "schedules": [{"width": WIDTH, "text_nodes": TEXT_NODES, "image_nodes": IMAGE_NODES}],
        }
    return record


def build_root_parts(root: Path) -> Path:
    """Write the shared parts of a tiny repository at `root` and return it."""
    torch.manual_seed(0)
    write_tokenizer(root / "tokenizer")
    (root / "scheduler").mkdir(parents=True)
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps(SCHEDULER))
    write_vae(root / "vae")
    write_encoder(root / "text_encoder")
    return root


def build_repository(root: Path) -> Path:
    """Write a tiny copy of the model repository at `root`, as published.

    The shared parts, one folder per published variant, and the 8-bit copies beside them (``-int8``).
    """
    full = build_full_repository(root.parent / f"{root.name}-full")
    return build_int8_repository(relinked(root, full, {}), full, suffix="-int8")


def build_full_repository(root: Path) -> Path:
    """Write a tiny repository of full-precision weights only: the shared parts and one folder per variant."""
    build_root_parts(root)
    for seed, item in enumerate(PUBLISHED, start=1):
        build_variant(root / item.folder, KINDS[item.model], seed=seed)
    return root


def build_variant(folder: Path, kind: str, *, seed: int = 0) -> Path:
    """Write a tiny variant folder of the given kind (``base``, ``distilled`` or ``fast``) and return it."""
    torch.manual_seed(seed)
    transformer = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=128,
        out_channels=None,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=HEAD_DIM,
        num_attention_heads=2,
        joint_attention_dim=3 * HIDDEN,
        timestep_guidance_channels=256,
        mlp_ratio=3.0,
        axes_dims_rope=(2, 2, 2, 2),
        rope_theta=2000,
        eps=1e-6,
        guidance_embeds=False,
    )
    nn.Module.to(transformer, torch.bfloat16)
    transformer.save_pretrained(folder)
    (folder / FILE).write_text(json.dumps(capabilities(kind)))
    return folder


def write_vae(folder: Path) -> None:
    """An autoencoder with toy widths and non-trivial batch-norm statistics."""
    vae = AutoencoderKLFlux2(
        block_out_channels=(8, 8, 8, 8), layers_per_block=1, norm_num_groups=8, mid_block_add_attention=False
    )
    mean, variance = vae.bn.running_mean, vae.bn.running_var
    assert mean is not None
    assert variance is not None
    with torch.no_grad():
        mean.normal_()
        variance.uniform_(0.5, 2.0)
    vae.save_pretrained(folder)


def write_tokenizer(folder: Path) -> None:
    """A byte-level tokenizer with Qwen's special tokens and chat framing: every text tokenizes byte by byte."""
    vocab = {character: index for index, character in enumerate(bytes_to_unicode().values())}
    # Byte-level: every text has tokens, so there is no unknown token (transformers' stub types it str).
    unknown: str = cast("str", None)
    tokenizer = Qwen2Tokenizer(
        vocab=vocab, merges=[], unk_token=unknown, bos_token=None, eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]})
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(folder)


def write_encoder(folder: Path) -> None:
    """A whole 36-layer Qwen3 language model with toy widths, sharded in the upstream key layout."""
    folder.mkdir(parents=True)
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        num_hidden_layers=36,
        vocab_size=512,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
    )
    config.architectures = ["Qwen3ForCausalLM"]
    config.save_pretrained(folder)
    state = dict(AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).state_dict())
    keys = sorted(state)
    shards = [keys[start : start + 40] for start in range(0, len(keys), 40)]
    weight_map: dict[str, str] = {}
    for index, chunk in enumerate(shards, start=1):
        name = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        save_file({key: state[key].contiguous() for key in chunk}, str(folder / name))
        weight_map.update(dict.fromkeys(chunk, name))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def relinked(root: Path, repository: Path, folders: dict[str, str]) -> Path:
    """Write at `root` a copy of `repository` made of symbolic links, with some variant folders pointing elsewhere.

    Args:
        root: The new repository root.
        repository: The repository to link to.
        folders: Variant folder of the new repository to the folder of `repository` it points to.

    Returns:
        The new repository root.
    """
    root.mkdir(parents=True, exist_ok=True)
    for entry in repository.iterdir():
        (root / entry.name).symlink_to(repository / folders.get(entry.name, entry.name), target_is_directory=True)
    return root


INT8_MINIMUM = 64
"""The fewest elements a weight of the tiny models needs to be stored in 8 bits (the release's threshold is 1 M)."""


def build_int8_repository(root: Path, repository: Path, *, suffix: str = "") -> Path:
    """Write the 8-bit copy of a tiny repository's transformers and text encoder.

    Args:
        root: Where the converted folders go: a new repository (``suffix=""``, the layout of a branch) or the
            repository itself (``suffix="-int8"``, the layout of folders beside the full-precision ones).
        repository: The tiny repository to convert.
        suffix: What the converted folders add to their names.

    Returns:
        `root`, whose other folders link to the repository's.
    """
    root.mkdir(parents=True, exist_ok=True)
    converted = ("text_encoder", *(item.folder for item in PUBLISHED if item.int8))
    for entry in sorted(repository.iterdir()):
        if entry.name in converted:
            int8.convert(entry, root / f"{entry.name}{suffix}", device=torch.device("cpu"), minimum=INT8_MINIMUM)
        elif not (root / entry.name).exists():
            (root / entry.name).symlink_to(entry, target_is_directory=True)
    return root
