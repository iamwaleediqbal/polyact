"""Regenerate `coordinates.json` from the library itself.

Run after changing anything in `polyact.coordinates`, and read the diff: a
change to these vectors is a change to the contract every consumer is holding
to, which is exactly the moment to look at it rather than the moment to skip
past it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from polyact.coordinates import (
    FARA_GRID,
    CoordinateSpace,
    FixedGrid,
    Resize,
    Screen,
    smart_resize,
    to_pixels,
)

HERE = Path(__file__).parent

_SPACES = {
    "pixel": CoordinateSpace.PIXEL,
    "normalized_1000": CoordinateSpace.NORMALIZED_1000,
    "fixed_grid": CoordinateSpace.FIXED_GRID,
    "normalized_999": CoordinateSpace.NORMALIZED_999,
    "normalized_1": CoordinateSpace.NORMALIZED_1,
    "resized_pixel": CoordinateSpace.RESIZED_PIXEL,
}

# The pixel budgets the checkpoints are documented with.
QWEN25 = Resize(factor=28, min_pixels=3136, max_pixels=12845056)
UI_TARS_15 = Resize(factor=28, min_pixels=78400, max_pixels=12845056)
HOLO1 = Resize(factor=28, min_pixels=3136, max_pixels=1003520)


def _resized(height: int, width: int, resize: Resize) -> tuple[int, int]:
    """The resized (height, width), spelled out rather than reused.

    The same rule as `_exact` below: this is a second transcription of the
    reference `smart_resize`, written from the published source and not from
    `polyact.coordinates`, so that the two have to agree instead of one being
    the other. `round` is Python's, which sends an exact half to the even
    neighbour, and that is the reference's behaviour.
    """
    factor = resize.factor
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > resize.max_pixels:
        beta = math.sqrt((height * width) / resize.max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < resize.min_pixels:
        beta = math.sqrt(resize.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _exact(
    space: str,
    raw: tuple[float, float],
    screen: Screen,
    grid: FixedGrid | None,
    resize: Resize | None = None,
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
    if space == "normalized_999":
        return x / 999.0 * screen.width, y / 999.0 * screen.height
    if space == "normalized_1":
        return x * screen.width, y * screen.height
    if space == "resized_pixel":
        assert resize is not None
        seen_height, seen_width = _resized(screen.height, screen.width, resize)
        return x / seen_width * screen.width, y / seen_height * screen.height
    assert grid is not None
    return x / grid.width * screen.width, y / grid.height * screen.height


def case(
    space: str,
    raw: tuple[float, float],
    size: tuple[int, int],
    why: str,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> dict:
    screen = Screen(*size)
    grid = grid or (FARA_GRID if space == "fixed_grid" else None)
    ex = _exact(space, raw, screen, grid, resize)
    px = to_pixels(raw, _SPACES[space], screen, grid, resize)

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
    if resize is not None and space == "resized_pixel":
        seen_height, seen_width = _resized(screen.height, screen.width, resize)
        built["resize"] = {
            "factor": resize.factor,
            "min_pixels": resize.min_pixels,
            "max_pixels": resize.max_pixels,
        }
        # What the model was looking at. A consumer that gets this wrong gets
        # every coordinate wrong, so it is published beside them.
        built["resized"] = {"width": seen_width, "height": seen_height}
    return built


def resize_case(size: tuple[int, int], resize: Resize, why: str) -> dict:
    """One smart_resize vector: a screen in, the resized image out."""
    width, height = size
    spelled = _resized(height, width, resize)
    library = smart_resize(height, width, resize.factor, resize.min_pixels, resize.max_pixels)
    assert spelled == library, (size, spelled, library)
    return {
        "screen": {"width": width, "height": height},
        "resize": {
            "factor": resize.factor,
            "min_pixels": resize.min_pixels,
            "max_pixels": resize.max_pixels,
        },
        "resized": {"width": spelled[1], "height": spelled[0]},
        "why": why,
    }


CONVERSIONS = [
    # The headline claim: three providers, three number pairs, one position.
    case("pixel", (960, 540), (1920, 1080),
         "OpenAI and Anthropic emit screenshot pixels: the middle is the middle."),
    case("normalized_1000", (500, 500), (1920, 1080),
         "Gemini emits 0-1000 on each axis. The same middle, in different numbers."),
    case("fixed_grid", (714, 448), (1920, 1080),
         "A model shown a 1428x896 image of a 1920x1080 screen answers in the image's pixels."),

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

    # 999 as the far edge. Read against 1000, every one of these lands short.
    case("normalized_999", (999, 999), (1920, 1080),
         "999 is the far edge here, and it still clamps to the last pixel."),
    case("normalized_999", (447, 81), (1080, 2400),
         "The recorded coordinate in the Qwen3-VL mobile cookbook, on a phone screen."),
    case("normalized_999", (500, 500), (1920, 1080),
         "Not the middle: 500/999 is past it, by a pixel on this screen."),

    # A fraction of each axis.
    case("normalized_1", (0.378, 0.23), (1280, 720),
         "A row of the Aguvis training data, on the screen its OSWorld agent assumes."),
    case("normalized_1", (0.5, 0.5), (1920, 1080),
         "The middle again, as a fraction."),
    case("normalized_1", (1.0, 1.0), (1920, 1080),
         "1.0 is the far edge and clamps to the last pixel."),

    # Pixels of the image the model's processor produced, not of the screen.
    case("resized_pixel", (966, 546), (1920, 1080),
         "The middle of the 1932x1092 image a 1920x1080 screenshot becomes.", resize=QWEN25),
    case("resized_pixel", (197, 525), (1920, 1080),
         "The UI-TARS coordinate guide's example answer, with its own pixel budget.",
         resize=UI_TARS_15),
    case("resized_pixel", (1890, 724), (2560, 1440),
         "A recorded Qwen2.5-VL answer. Its cookbook prints the resized size as 2548x1428.",
         resize=QWEN25),
    case("resized_pixel", (714, 448), (1440, 900),
         "Fara-7B at its default viewport, which resizes to the 1428x896 it is known for.",
         resize=QWEN25),
    case("resized_pixel", (683, 384), (1366, 768),
         "An odd screen: 1366 is not a multiple of 28 and becomes 1372, 768 becomes 756.",
         resize=QWEN25),
    case("resized_pixel", (2380, 1344), (7680, 4320),
         "Above max_pixels. An 8K screenshot is scaled down to 4760x2688 before the "
         "model sees it, and the answer is in that image.", resize=QWEN25),
    case("resized_pixel", (2380, 1358), (7680, 4320),
         "y converts to exactly 2182.5. Rounding sends a half to the even pixel, 2182.",
         resize=QWEN25),
    case("resized_pixel", (2380, 42), (7680, 4320),
         "y converts to exactly 67.5, and the even pixel is 68. A consumer that rounds "
         "half up agrees here and disagrees on the case above.", resize=QWEN25),
    case("resized_pixel", (700, 392), (3840, 2160),
         "The same 4K screen under a smaller budget is a 1316x728 image. The budget "
         "belongs to the checkpoint and changes every coordinate.", resize=HOLO1),
    case("resized_pixel", (168, 126), (200, 160),
         "Below min_pixels. A small crop is scaled up to 336x252 under UI-TARS's "
         "floor of 100 tokens.", resize=UI_TARS_15),
    case("resized_pixel", (28, 28), (70, 42),
         "Both sides are an exact half of the factor away from two multiples. 70/28 is "
         "2.5 and rounds to 2; 42/28 is 1.5 and also rounds to 2.", resize=QWEN25),
]

RESIZES = [
    resize_case((1920, 1080), QWEN25,
                "The common case. Not an identity: each side moves to a multiple of 28."),
    resize_case((1440, 900), QWEN25, "Fara-7B's default viewport."),
    resize_case((2560, 1440), QWEN25, "The Qwen2.5-VL cookbook's screenshot."),
    resize_case((1366, 768), QWEN25, "Neither side is a multiple of 28."),
    resize_case((1080, 2400), QWEN25, "A phone, taller than it is wide."),
    resize_case((7680, 4320), QWEN25, "Above max_pixels: scaled down, each side floored."),
    resize_case((3840, 2160), HOLO1, "A 4K screen under a budget of 1280 tokens."),
    resize_case((200, 160), UI_TARS_15, "Below min_pixels: scaled up, each side ceiled."),
    resize_case((70, 42), QWEN25,
                "Exact halves. 2.5 rounds to 2 and 1.5 rounds to 2: half to even. A port "
                "that rounds half up answers 84x56."),
    resize_case((98, 126), QWEN25,
                "3.5 rounds to 4 and 4.5 rounds to 4: the other two half cases."),
    resize_case((10, 10), QWEN25, "Smaller than one factor on both sides: at least one tile."),
]

SPEC = {
    "version": 2,
    "generated_by": "polyact/conformance/generate.py",
    "note": (
        "Coordinate conformance vectors. polyact is the specification; every "
        "consumer is expected to agree with these numbers. `exact` is the "
        "conversion before rounding, which is the part a consumer working in "
        "floating-point CSS pixels must match. `pixels` is polyact's own "
        "contract on top of that: round, sending an exact half to the even pixel, "
        "then clamp into the screen, because a "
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
            "providers": ["gemini", "qwen3-vl", "ui-tars 1.0", "fara1.5", "glm-v", "cogagent",
                          "holo2"],
        },
        "normalized_999": {
            "polyact": "CoordinateSpace.NORMALIZED_999",
            "rule": "(value / 999) * dimension",
            "providers": ["mai-ui", "qwen3-vl mobile cookbook"],
        },
        "normalized_1": {
            "polyact": "CoordinateSpace.NORMALIZED_1",
            "rule": "value * dimension",
            "providers": ["aguvis", "showui"],
        },
        "fixed_grid": {
            "polyact": "CoordinateSpace.FIXED_GRID",
            "rule": "(value / grid_dimension) * dimension",
            "providers": ["any model shown an image of a known, different size: a "
                          "downscaled screenshot, a fixed canvas"],
        },
        "resized_pixel": {
            "polyact": "CoordinateSpace.RESIZED_PIXEL",
            "rule": "(value / resized_dimension) * dimension, where the resized size is "
                    "smart_resize(height, width, factor, min_pixels, max_pixels)",
            "providers": ["qwen2.5-vl", "ui-tars-1.5", "opencua", "fara-7b", "holo1",
                          "holo1.5", "jedi"],
        },
    },
    "smart_resize": {
        "rule": [
            "h = max(factor, round(height / factor) * factor); the same for w",
            "if h * w > max_pixels: beta = sqrt(height * width / max_pixels); "
            "h = floor(height / beta / factor) * factor; the same for w",
            "else if h * w < min_pixels: beta = sqrt(min_pixels / (height * width)); "
            "h = ceil(height * beta / factor) * factor; the same for w",
        ],
        "rounding": "round() sends an exact half to the even neighbour, as Python's does. "
                    "JavaScript's Math.round does not and disagrees on the half cases.",
        "source": "qwen_vl_utils/vision_process.py in QwenLM/Qwen3-VL; repeated in "
                  "ui_tars/action_parser.py in bytedance/UI-TARS",
        "cases": RESIZES,
    },
    "declarations": [
        {"model": "google/gemini-3.7-flash", "space": "normalized_1000",
         "source": "Gemini computer use documents the conversion as (value / 1000) * dimension."},
        {"model": "qwen/qwen3-vl-30b-instruct", "space": "normalized_1000",
         "source": "The Qwen3-VL computer-use cookbook builds the tool with a 1000x1000 "
                   "display and divides the answer by 1000."},
        {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "space": "resized_pixel",
         "source": "The Qwen2.5-VL computer-use cookbook tells the model the smart-resized "
                   "size is the screen resolution."},
        {"model": "ByteDance-Seed/UI-TARS-1.5-7B", "space": "resized_pixel",
         "source": "UI-TARS README_coordinates.md divides the answer by the smart-resized "
                   "width and height."},
        {"model": "bytedance-research/UI-TARS-7B-DPO", "space": "normalized_1000",
         "source": "UI-TARS README_v1.md: divide each component by 1000."},
        {"model": "xlangai/OpenCUA-7B", "space": "resized_pixel",
         "source": "The OpenCUA model card: coordinates are on the smart-resized image."},
        {"model": "microsoft/Fara-7B", "space": "resized_pixel",
         "source": "fara_agent.py rescales by viewport / smart-resized size."},
        {"model": "Tongyi-MAI/MAI-UI-8B", "space": "normalized_999",
         "source": "mai_naivigation_agent.py sets SCALE_FACTOR = 999."},
        {"model": "xlangai/Aguvis-7B-720P", "space": "normalized_1",
         "source": "The Aguvis training data and its OSWorld agent use fractions of the screen."},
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
    print(f"wrote {path} — {len(CONVERSIONS)} conversions, {len(RESIZES)} resizes")


if __name__ == "__main__":
    main()
