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

from polyact.coordinates import CoordinateSpace, FixedGrid, Screen, to_pixels

SPEC = json.loads((Path(__file__).parent.parent / "conformance" / "coordinates.json").read_text())

_SPACES = {
    "pixel": CoordinateSpace.PIXEL,
    "normalized_1000": CoordinateSpace.NORMALIZED_1000,
    "fixed_grid": CoordinateSpace.FIXED_GRID,
}


def test_every_published_vector_still_holds():
    for case in SPEC["conversions"]:
        screen = Screen(case["screen"]["width"], case["screen"]["height"])
        grid = FixedGrid(**case["grid"]) if "grid" in case else None
        got = to_pixels(
            (case["raw"]["x"], case["raw"]["y"]),
            _SPACES[case["space"]],
            screen,
            grid,
        )
        assert got == (case["pixels"]["x"], case["pixels"]["y"]), (
            f"{case['space']} {case['raw']} on {screen.width}x{screen.height}: {case['why']}"
        )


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
    assert {case["space"] for case in middle} == {"pixel", "normalized_1000", "fixed_grid"}
    # And they did not contain the same numbers.
    assert len({(c["raw"]["x"], c["raw"]["y"]) for c in middle}) == 3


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
