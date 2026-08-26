"""Regenerate `coordinates.json` from the library itself.

Run after changing anything in `polyact.coordinates`, and read the diff: a
change to these vectors is a change to the contract every consumer is holding
to, which is exactly the moment to look at it rather than the moment to skip
past it.
"""

from __future__ import annotations

import json
from pathlib import Path

from polyact.coordinates import FARA_GRID, CoordinateSpace, FixedGrid, Screen, to_pixels

HERE = Path(__file__).parent

_SPACES = {
    "pixel": CoordinateSpace.PIXEL,
    "normalized_1000": CoordinateSpace.NORMALIZED_1000,
    "fixed_grid": CoordinateSpace.FIXED_GRID,
}


def _exact(
    space: str, raw: tuple[float, float], screen: Screen, grid: FixedGrid | None
) -> tuple[float, float]:
    """The conversion before rounding, spelled out rather than reused.

    Deliberately not a call into the library: a vector file whose expectations
    are produced by the code under test only proves the code equals itself.
    """
    x, y = raw
    if space == "pixel":
        return float(x), float(y)
    if space == "normalized_1000":
        return x / 1000.0 * screen.width, y / 1000.0 * screen.height
    assert grid is not None
    return x / grid.width * screen.width, y / grid.height * screen.height


def case(
    space: str,
    raw: tuple[float, float],
    size: tuple[int, int],
    why: str,
    grid: FixedGrid | None = None,
) -> dict:
    screen = Screen(*size)
    grid = grid or (FARA_GRID if space == "fixed_grid" else None)
    ex = _exact(space, raw, screen, grid)
    px = to_pixels(raw, _SPACES[space], screen, grid)

    built = {
        "space": space,
        "raw": {"x": raw[0], "y": raw[1]},
        "screen": {"width": screen.width, "height": screen.height},
        "exact": {"x": ex[0], "y": ex[1]},
        "pixels": {"x": px[0], "y": px[1]},
        "why": why,
    }
    if grid is not None and space == "fixed_grid":
        built["grid"] = {"width": grid.width, "height": grid.height, "patch": grid.patch}
    return built


CONVERSIONS = [
    # The headline claim: three providers, three number pairs, one position.
    case("pixel", (960, 540), (1920, 1080),
         "OpenAI and Anthropic emit screenshot pixels: the middle is the middle."),
    case("normalized_1000", (500, 500), (1920, 1080),
         "Gemini emits 0-1000 on each axis. The same middle, in different numbers."),
    case("fixed_grid", (714, 448), (1920, 1080),
         "Fara-7B answers in its 1428x896 training canvas whatever it was shown."),

    # The corner, where the off-by-one lives.
    case("normalized_1000", (1000, 1000), (1920, 1080),
         "1000 means the far edge, and the far edge of 1920 pixels is 1919."),
    case("normalized_1000", (0, 0), (1920, 1080),
         "The origin is the origin in every space."),
    case("pixel", (1919, 1079), (1920, 1080),
         "The last addressable pixel, unchanged."),

    # The screen the agentscore harness actually drives.
    case("normalized_1000", (424, 630), (1180, 720),
         "A real recorded Gemini coordinate from the published runs."),
    case("normalized_1000", (500, 400), (1180, 720),
         "Legal as pixels and legal as a grid value: the ambiguous case no rule settles."),
    case("pixel", (500, 400), (1180, 720),
         "The same pair read the other way, which is why the page has to decide it."),

    # Rounding, on a screen whose axes do not divide evenly.
    case("normalized_1000", (333, 667), (1366, 768),
         "Neither axis divides evenly; the result is rounded, not truncated."),
    case("normalized_1000", (1, 1), (1366, 768),
         "Rounds to the origin rather than to a pixel nobody aimed at."),
]

SPEC = {
    "version": 1,
    "generated_by": "polyact/conformance/generate.py",
    "note": (
        "Coordinate conformance vectors. polyact is the specification; every "
        "consumer is expected to agree with these numbers. `exact` is the "
        "conversion before rounding, which is the part a consumer working in "
        "floating-point CSS pixels must match. `pixels` is polyact's own "
        "contract on top of that: round, then clamp into the screen, because a "
        "model that says 1000 on a 0-1000 axis means the far edge and the far "
        "edge of a 1920px screen is pixel 1919, not 1920."
    ),
    "spaces": {
        "pixel": {
            "polyact": "CoordinateSpace.PIXEL",
            "rule": "the value is already a screenshot pixel",
            "providers": ["openai", "anthropic"],
        },
        "normalized_1000": {
            "polyact": "CoordinateSpace.NORMALIZED_1000",
            "rule": "(value / 1000) * dimension",
            "providers": ["gemini", "qwen-family grounding checkpoints"],
        },
        "fixed_grid": {
            "polyact": "CoordinateSpace.FIXED_GRID",
            "rule": "(value / grid_dimension) * dimension",
            "providers": ["fara-7b and similar fixed-canvas checkpoints"],
        },
    },
    "declarations": [
        {"model": "google/gemini-3.7-flash", "space": "normalized_1000",
         "source": "Gemini computer use documents the conversion as (value / 1000) * dimension."},
        {"model": "qwen/qwen3-vl-30b-instruct", "space": "normalized_1000",
         "source": "Qwen-family grounding checkpoints are trained on the normalised grid."},
        {"model": "anthropic/claude-sonnet-5", "space": "pixel",
         "source": "Claude's computer use tool returns the pixel space of the "
                   "screenshots you supply."},
        {"model": "openai/gpt-5.6-luna", "space": "pixel",
         "source": "OpenAI Responses computer use emits screenshot pixels."},
        {"model": "dots-studio/dots-3-note-preview:free", "space": None,
         "source": "Nothing published. Resolved from the coordinates themselves."},
        {"model": "thinkingmachines/inkling:free", "space": None,
         "source": "Nothing published. Resolved from the coordinates themselves."},
    ],
    "conversions": CONVERSIONS,
}


def main() -> None:
    path = HERE / "coordinates.json"
    path.write_text(json.dumps(SPEC, indent=2) + "\n")
    print(f"wrote {path} — {len(CONVERSIONS)} vectors")


if __name__ == "__main__":
    main()
