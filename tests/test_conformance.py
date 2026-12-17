"""The library must agree with the spec it publishes.

`conformance/coordinates.json` is committed, not generated at test time. That
is the whole point: a spec rebuilt from the implementation it constrains proves
only that the code equals itself. Regenerating it is a deliberate act with a
diff to read, and this test is what makes the diff matter.

The same file is read by the TypeScript runner in agentscore, which drives a
real browser against these rules. If the arithmetic here moves, this goes red;
if it moves there, theirs does.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyact.coordinates import (
    CoordinateSpace,
    FixedGrid,
    Resize,
    Screen,
    smart_resize,
    to_pixels,
)

SPEC = json.loads((Path(__file__).parent.parent / "conformance" / "coordinates.json").read_text())

_SPACES = {space.value: space for space in CoordinateSpace}


def test_every_published_vector_still_holds():
    for case in SPEC["conversions"]:
        screen = Screen(case["screen"]["width"], case["screen"]["height"])
        grid = FixedGrid(**case["grid"]) if "grid" in case else None
        resize = Resize(**case["resize"]) if "resize" in case else None
        got = to_pixels(
            (case["raw"]["x"], case["raw"]["y"]),
            _SPACES[case["space"]],
            screen,
            grid,
            resize,
        )
        assert got == (case["pixels"]["x"], case["pixels"]["y"]), (
            f"{case['space']} {case['raw']} on {screen.width}x{screen.height}: {case['why']}"
        )
        if resize is not None:
            assert resize.size(screen) == (case["resized"]["width"], case["resized"]["height"])


def test_every_published_resize_still_holds():
    for case in SPEC["smart_resize"]["cases"]:
        got = smart_resize(case["screen"]["height"], case["screen"]["width"], **case["resize"])
        assert got == (case["resized"]["height"], case["resized"]["width"]), case["why"]


def test_the_resize_vectors_cover_what_the_rule_branches_on():
    cases = SPEC["smart_resize"]["cases"]

    def area(size):
        return size["width"] * size["height"]

    above = [c for c in cases if area(c["screen"]) > c["resize"]["max_pixels"]]
    below = [c for c in cases if area(c["screen"]) < c["resize"]["min_pixels"]]
    odd = [c for c in cases if c["screen"]["width"] % c["resize"]["factor"]
           and c["screen"]["height"] % c["resize"]["factor"]]
    halves = [c for c in cases
              if (c["screen"]["width"] / c["resize"]["factor"]) % 1 == 0.5
              and (c["screen"]["height"] / c["resize"]["factor"]) % 1 == 0.5]
    assert above and below and odd
    # Both directions of half-to-even: one case rounds its halves down, one up.
    assert len(halves) >= 2


def test_a_conversion_lands_on_an_exact_half_and_goes_to_the_even_pixel():
    halves = [
        case for case in SPEC["conversions"]
        if case["space"] == "resized_pixel" and case["exact"]["y"] % 1 == 0.5
    ]
    assert {case["pixels"]["y"] for case in halves} == {2182, 68}


def test_the_resize_is_not_optional_for_resized_pixels():
    with pytest.raises(ValueError):
        to_pixels((1, 1), CoordinateSpace.RESIZED_PIXEL, Screen(1920, 1080))


def test_the_spec_covers_every_space_the_library_has():
    # A space with no vector is a space no consumer is being held to.
    assert set(SPEC["spaces"]) == {s.value for s in CoordinateSpace}
    covered = {case["space"] for case in SPEC["conversions"]}
    assert covered == set(SPEC["spaces"])


def test_three_providers_one_position():
    # The claim the README opens with, as an assertion rather than a sentence:
    # three different number pairs, three different spaces, the same pixel.
    middle = [
        case
        for case in SPEC["conversions"]
        if case["screen"] == {"width": 1920, "height": 1080}
        and case["pixels"] == {"x": 960, "y": 540}
    ]
    assert {case["space"] for case in middle} >= {"pixel", "normalized_1000", "fixed_grid"}
    # And they did not contain the same numbers.
    assert len({(c["raw"]["x"], c["raw"]["y"]) for c in middle}) == len(middle) >= 3


def test_the_far_edge_is_the_last_pixel_not_one_past_it():
    corner = next(
        case
        for case in SPEC["conversions"]
        if case["space"] == "normalized_1000" and case["raw"] == {"x": 1000, "y": 1000}
    )
    assert corner["pixels"] == {"x": 1919, "y": 1079}
    # The unrounded conversion really does land on 1920: the clamp is doing
    # work, and is not an accident of the arithmetic.
    assert corner["exact"] == {"x": 1920.0, "y": 1080.0}


def test_declared_conventions_name_a_space_the_spec_defines():
    for declaration in SPEC["declarations"]:
        space = declaration["space"]
        assert space is None or space in SPEC["spaces"], declaration
        # A declaration without a citation is folklore, and folklore is what
        # this file exists to replace.
        assert declaration["source"].strip()
