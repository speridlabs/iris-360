"""The prompt enhancer's writer in this package: the text encoder's own language model, sampled where it lives.

No network and no key: the Qwen3 of the model repository's ``text_encoder`` folder is loaded whole once
(`TextEncoder` with ``writes=True``) and both encodes prompts and writes their rewrites. Sampling is seeded: the same
request and seed give the same text on the same card, and the caller's random state is left as it was.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from transformers import GenerationConfig

from iris360.errors import InvalidRequestError

if TYPE_CHECKING:
    from transformers import PreTrainedModel

    # The type transformers gives a model that generates; transformers is pinned exactly (pyproject.toml).
    from transformers._typing import GenerativePreTrainedModel

    from iris360.text.encoder import TextEncoder
    from iris360.text.enhancer import EnhancerConfig


class LocalWriter:
    """Write with the language model of a text encoder loaded with ``writes=True``.

    Args:
        encoder: The text encoder; its `TextEncoder.language` writes.
        config: The enhancer's sampling settings.

    Raises:
        InvalidRequestError: The text encoder was loaded without its language model.
    """

    def __init__(self, encoder: TextEncoder, config: EnhancerConfig) -> None:
        """Initialize; the class docstring describes the arguments."""
        if encoder.language is None:
            msg = "the text encoder was loaded without its language model (writes=False): it cannot rewrite prompts"
            raise InvalidRequestError(msg)
        self.encoder = encoder
        self.config = config
        tokenizer = encoder.tokenizer
        stops = [tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")]
        self.generation = GenerationConfig(
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            max_new_tokens=config.max_new_tokens,
            eos_token_id=stops,
            pad_token_id=tokenizer.pad_token_id,
        )

    @property
    def language(self) -> PreTrainedModel:
        """The language model that writes."""
        return cast("PreTrainedModel", self.encoder.language)

    def write(self, system: str, request: str, *, seed: int) -> str:
        """Answer a request following the instructions, on the device the language model is on now.

        Args:
            system: The instructions and examples (the system turn).
            request: The request (the user turn).
            seed: Seed of the sampling.

        Returns:
            The answer, special tokens removed.
        """
        tokenizer = self.encoder.tokenizer
        chat = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": request}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(cast("str", chat), return_tensors="pt")
        device = self.language.device
        ids, mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)
        cards = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
        with torch.inference_mode(), torch.random.fork_rng(devices=cards):
            torch.manual_seed(seed)
            generator = cast("GenerativePreTrainedModel", self.language)
            output = generator.generate(input_ids=ids, attention_mask=mask, generation_config=self.generation)
        return cast("str", tokenizer.decode(output[0, ids.shape[1] :], skip_special_tokens=True))
