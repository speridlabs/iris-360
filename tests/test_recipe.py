"""Recipes are data, and inconsistent ones are refused."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import pytest

from iris360.errors import InvalidRequestError
from iris360.recipe import (
    CAMERA_TRIPOD,
    DEV_BASE_RECIPE,
    DEV_DISTILLED_RECIPE,
    DEV_FAST_RECIPE,
    MAX_STEPS,
    NEGATIVE_PROMPT,
    POLE_DEFECTS,
    REFERENCE_SHIFT,
)


def test_the_negative_prompt_names_the_capture_defects() -> None:
    """The negative prompt names the capture defects: three at the poles and the camera's stand."""
    assert NEGATIVE_PROMPT == (
        "Visible equipment obstructs part of the panorama. An opaque cover or missing region is visible in the "
        "panorama. Localized blur or smearing is visible in the panorama. Camera tripod."
    )
    assert NEGATIVE_PROMPT == " ".join((*POLE_DEFECTS, CAMERA_TRIPOD)) == DEV_BASE_RECIPE.negative
    assert DEV_DISTILLED_RECIPE.negative == DEV_FAST_RECIPE.negative == ""


def test_the_base_recipe_guides_text_and_photographs_as_trained() -> None:
    """The base recipe guides text and photographs as trained."""
    recipe = DEV_BASE_RECIPE
    assert (recipe.cfg, recipe.negative_cfg, recipe.joint_sigma_floor) == (3.5, 2.5, 0.95)
    assert [recipe.joint_scale(n, caption=False) for n in (1, 2, 3, 4)] == [6.0, 12.0, 8.0, 8.0]
    assert recipe.joint_scale(2, caption=True) == 4.5
    assert recipe.widths == (3200,)
    assert recipe.width == 3200
    assert recipe.max_references == 4
    assert recipe.flow_shift(3200, references=False) == 3.0
    assert recipe.flow_shift(3200, references=True) == REFERENCE_SHIFT


def test_the_fast_recipe_is_the_distilled_recipe_in_eight_calls() -> None:
    """The fast recipe is the distilled recipe in eight calls."""
    differing = {
        field.name
        for field in fields(DEV_FAST_RECIPE)
        if getattr(DEV_FAST_RECIPE, field.name) != getattr(DEV_DISTILLED_RECIPE, field.name)
    }
    assert differing == {"steps", "full_steps", "full_model"}
    assert (DEV_FAST_RECIPE.steps, DEV_FAST_RECIPE.schedule_steps, DEV_FAST_RECIPE.few_step) == (8, 50, True)
    assert DEV_DISTILLED_RECIPE.schedule_steps == 50
    assert not DEV_DISTILLED_RECIPE.few_step


@pytest.mark.parametrize("guided", [{"cfg": 3.5}, {"negative": "blur"}])
def test_a_distilled_recipe_cannot_guide(guided: dict[str, Any]) -> None:
    """A distilled recipe cannot guide."""
    with pytest.raises(ValueError, match="one conditional forward"):
        replace(DEV_DISTILLED_RECIPE, **guided)
    with pytest.raises(ValueError, match="one conditional forward"):
        replace(DEV_DISTILLED_RECIPE, joint_cfg=4.5, negative_cfg=2.5)


@pytest.mark.parametrize(
    ("changes", "rule"),
    [
        ({"cfg": 0.5}, "start at 1"),
        ({"negative_cfg": None}, "give both or neither"),
        ({"joint_sigma_floor": 1.0}, r"in \[0, 1\)"),
        ({"cfg": 4.0}, "1 \\+ negative_cfg"),
        ({"width": 2560}, "not one of the supported widths"),
        ({"view_shapes": ((100, 100),)}, "multiples of 16"),
        ({"guided_model": "dev-base"}, "guidance-distilled recipe only"),
        ({"full_model": "dev-distilled"}, "few-step recipe only"),
    ],
)
def test_inconsistent_recipes_are_refused(changes: dict[str, Any], rule: str) -> None:
    """Inconsistent recipes are refused."""
    with pytest.raises(ValueError, match=rule):
        replace(DEV_BASE_RECIPE, **changes)


@pytest.mark.parametrize("changes", [{"steps": 50}, {"full_steps": MAX_STEPS + 1}, {"full_model": None}])
def test_a_few_step_recipe_samples_fewer_calls_than_its_full_schedule(changes: dict[str, Any]) -> None:
    """A few step recipe samples fewer calls than its full schedule."""
    with pytest.raises(ValueError, match="few-step recipe"):
        replace(DEV_FAST_RECIPE, **changes)


def test_widths_and_refusals_name_what_is_trained_and_what_to_use() -> None:
    """Widths and refusals name what is trained and what to use."""
    for recipe in (DEV_BASE_RECIPE, DEV_DISTILLED_RECIPE, DEV_FAST_RECIPE):
        recipe.check_width(3200)
        with pytest.raises(InvalidRequestError, match="makes 3200 x 1600 only"):
            recipe.check_width(2048)
    assert "variant 'base' (dev-base) takes both" in DEV_DISTILLED_RECIPE.distilled_refusal()
    assert "variant 'dev' (dev-distilled) takes any number of steps" in DEV_FAST_RECIPE.few_step_refusal()
