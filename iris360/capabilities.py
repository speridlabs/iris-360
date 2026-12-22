"""The capability record a weight folder carries, and its agreement with a recipe.

Every published variant folder holds ``capabilities.json``: what the weights take and make. A
model refuses weights whose record disagrees with its recipe, because guidance applied to guidance-distilled weights
is applied twice, guided weights sampled with one forward are unguided, and a few-step model sampled off its nodes
returns noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from iris360.errors import IncompatibleWeightsError
from iris360.few_step import FewStep

if TYPE_CHECKING:
    from pathlib import Path

    from iris360.recipe import Recipe

FILE: Final = "capabilities.json"
"""Name of the record inside a transformer folder."""

SCHEMA: Final = "panorama-capabilities/1"
"""The only schema version this package reads."""


@dataclass(frozen=True, slots=True)
class Distillation:
    """How guidance was distilled into the weights.

    Attributes:
        calls: Steps of the schedule the guidance was distilled for.
        width: Output width the guidance was distilled at.
        text_flow_shift: Flow shift of text requests at that width.
        image_flow_shift: Flow shift of requests with photographs at that width.
    """

    calls: int
    width: int
    text_flow_shift: float
    image_flow_shift: float


@dataclass(frozen=True, slots=True)
class Capabilities:
    """A parsed capability record.

    Attributes:
        base_model: Hugging Face id of the model the transformer was fine-tuned from.
        base_revision: Commit of the base model the frozen parts (text encoder, VAE, tokenizer) come from.
        max_references: Largest number of photographs the weights take.
        distillation: The guidance distillation, or None for guided weights.
        few_step: The few-step declaration, or None for weights sampled at every step of their schedule.
    """

    base_model: str
    base_revision: str
    max_references: int
    distillation: Distillation | None
    few_step: FewStep | None

    @staticmethod
    def read(folder: Path) -> Capabilities:
        """Read the record of a transformer folder.

        Args:
            folder: A variant folder (the transformer's own folder).

        Returns:
            The parsed record.

        Raises:
            IncompatibleWeightsError: The record is missing, of another schema or malformed.
        """
        path = folder / FILE
        if not path.is_file():
            msg = f"{path} is missing: these are not weights of this package"
            raise IncompatibleWeightsError(msg)
        record = json.loads(path.read_text())
        if not isinstance(record, dict) or record.get("schema_version") != SCHEMA:
            msg = f"{path} is not a {SCHEMA} record"
            raise IncompatibleWeightsError(msg)
        base, revision = record.get("base_model"), record.get("base_revision")
        references = record.get("maximum_reference_images")
        if not isinstance(base, str) or not isinstance(revision, str) or type(references) is not int:
            msg = f"{path} does not name its base model, revision and photograph limit"
            raise IncompatibleWeightsError(msg)
        distilled, few = record.get("guidance_distillation"), record.get("few_step")
        return Capabilities(
            base,
            revision,
            references,
            _distillation(distilled, path),
            None if few is None else FewStep.read(_block(few, path)),
        )

    def check_base(self, model: str, revision: str) -> None:
        """Refuse weights made for frozen parts other than the ones this package reads.

        Args:
            model: The base model whose frozen parts are read.
            revision: Its commit.

        Raises:
            IncompatibleWeightsError: The record names another base model or another commit of it.
        """
        if (self.base_model, self.base_revision) != (model, revision):
            msg = (
                f"these weights were made for other frozen parts (commit {self.base_revision[:12]}) than the ones "
                f"this package reads (commit {revision[:12]}); load the weights of this release"
            )
            raise IncompatibleWeightsError(msg)

    def check(self, recipe: Recipe) -> None:
        """Refuse a recipe that would sample these weights in a way they were not trained for.

        Args:
            recipe: The recipe the model is about to sample with.

        Raises:
            IncompatibleWeightsError: The weights and the recipe disagree; the message says how.
        """
        if self.max_references != recipe.max_references:
            msg = f"the weights take up to {self.max_references} photographs and the recipe {recipe.max_references}"
            raise IncompatibleWeightsError(msg)
        self._check_distillation(recipe)
        self._check_few_step(recipe)

    def _check_distillation(self, recipe: Recipe) -> None:
        distilled = self.distillation is not None
        if distilled != recipe.guidance_distilled:
            kind = "guidance-distilled" if distilled else "guided (not distilled)"
            sampling = "one forward a step" if recipe.guidance_distilled else "guidance"
            msg = (
                f"these weights are {kind} and the recipe samples them with {sampling}: "
                "load them with the class of their model"
            )
            raise IncompatibleWeightsError(msg)
        if self.distillation is None:
            return
        block = self.distillation
        declared = (block.calls, block.text_flow_shift, block.image_flow_shift)
        served = (
            recipe.schedule_steps,
            recipe.flow_shift(block.width, references=False),
            recipe.flow_shift(block.width, references=True),
        )
        if declared != served:
            msg = (
                f"the weights were distilled for (steps, text shift, image shift) "
                f"{declared} at {block.width}; the recipe samples {served}"
            )
            raise IncompatibleWeightsError(msg)

    def _check_few_step(self, recipe: Recipe) -> None:
        if self.few_step is None:
            if recipe.few_step:
                msg = "the recipe samples a few-step model and these weights declare no few-step nodes"
                raise IncompatibleWeightsError(msg)
            return
        if not recipe.few_step:
            msg = f"these weights are {self.few_step.describe()} and the recipe samples every step of its schedule"
            raise IncompatibleWeightsError(msg)
        if (self.few_step.calls, self.few_step.schedule_steps) != (recipe.steps, recipe.full_steps):
            msg = (
                f"these weights are {self.few_step.describe()}; the recipe samples "
                f"{recipe.steps} calls of a schedule of {recipe.full_steps} steps"
            )
            raise IncompatibleWeightsError(msg)


def _block(value: object, path: Path) -> dict[str, object]:
    if not isinstance(value, dict):
        msg = f"{path} has a malformed block"
        raise IncompatibleWeightsError(msg)
    return {str(key): item for key, item in value.items()}


def _distillation(value: object, path: Path) -> Distillation | None:
    if value is None:
        return None
    block = _block(value, path)
    calls, width = block.get("calls"), block.get("width")
    text, image = block.get("text_flow_shift"), block.get("image_flow_shift")
    if type(calls) is not int or type(width) is not int:
        msg = f"{path} declares a guidance distillation without its steps and width"
        raise IncompatibleWeightsError(msg)
    if not isinstance(text, int | float) or not isinstance(image, int | float):
        msg = f"{path} declares a guidance distillation without its flow shifts"
        raise IncompatibleWeightsError(msg)
    return Distillation(calls, width, float(text), float(image))
