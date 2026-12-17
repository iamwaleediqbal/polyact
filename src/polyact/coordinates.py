"""Coordinate space conversion.

The single most under-documented incompatibility between computer-use models is
that they do not agree on what a coordinate means.

* OpenAI and Anthropic emit **screenshot pixels**. If you sent a 1920x1080
  screenshot, ``(960, 540)`` is the middle.
* Gemini, Qwen3-VL and UI-TARS 1.0 emit a **0-1000 normalised** value on each
  axis, independent of the real resolution. A few models use 999 or 1.0 as
  the far edge instead.
* Qwen2.5-VL and the checkpoints built on it (UI-TARS-1.5, OpenCUA, Fara-7B)
  emit pixels of the **resized image** their processor produced, which is the
  screenshot with each side moved to a multiple of 28 and the whole scaled
  into a pixel budget. It is close to the screenshot and is not the screenshot.
* A caller that downscales a screenshot before sending it gets answers in the
  **downscaled image**, a fixed grid of known size.

Getting this wrong does not raise. It produces an agent that clicks slightly
off, or clicks the top-left eighth of the screen forever, and every downstream
metric silently degrades. So conversion is explicit and always ends in real
screen pixels.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum


class CoordinateSpace(str, Enum):
    """The spaces a computer-use model answers in.

    A ``str`` enum on purpose: it serialises into a trace as its own name, and
    callers can pass the plain string. Comparisons below are ``==`` rather than
    ``is`` for that second reason — ``to_pixels(p, "pixel", screen)`` reads as
    obviously correct and, under ``is``, silently fell through to "unknown
    coordinate space".
    """

    PIXEL = "pixel"
    NORMALIZED_1000 = "normalized_1000"
    # The same idea with 999 as the far edge. Not a typo for the one above:
    # reference code for several checkpoints divides by 999, and reading their
    # answers against 1000 lands every click 0.1% short.
    NORMALIZED_999 = "normalized_999"
    FIXED_GRID = "fixed_grid"
    # Pixels of the image *after* the model's own preprocessor resized it. The
    # numbers look like screen pixels and are not: see :class:`Resize`.
    RESIZED_PIXEL = "resized_pixel"
    # A fraction of each axis, 0.0 to 1.0.
    NORMALIZED_1 = "normalized_1"


@dataclass(frozen=True)
class Screen:
    """The real screenshot the harness captured."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"screen must be positive, got {self.width}x{self.height}")


@dataclass(frozen=True)
class FixedGrid:
    """The canvas a fixed-grid model believes it is looking at.

    ``patch`` is the vision transformer patch size. A grid that is not an exact
    multiple of the patch size means the model was trained on padded or cropped
    input, and coordinates near the right and bottom edges drift. We refuse to
    guess about that, so construction validates it.
    """

    width: int
    height: int
    patch: int = 28

    def __post_init__(self) -> None:
        if self.width % self.patch or self.height % self.patch:
            raise ValueError(
                f"grid {self.width}x{self.height} is not patch-aligned to {self.patch} "
                f"({self.width / self.patch:.2f} x {self.height / self.patch:.2f} patches)"
            )

    @property
    def patches(self) -> tuple[int, int]:
        return self.width // self.patch, self.height // self.patch


@dataclass(frozen=True)
class Resize:
    """How a model's preprocessor resizes a screenshot before the model sees it.

    Qwen2-VL and Qwen2.5-VL do not look at the image you sent. Their processor
    first snaps each side to a multiple of ``factor`` and, if the result falls
    outside a pixel budget, rescales it to fit. Checkpoints built on
    Qwen2.5-VL then answer in the pixels of *that* image. On a 1920x1080
    screenshot the resized image is 1932x1092, so reading the answer as screen
    pixels is off by under 1% and nobody notices; raise the budget ceiling or
    send a 4K screenshot and it is off by a third.

    The defaults are the reference values in ``qwen_vl_utils`` at factor 28:
    4 and 16384 visual tokens. Checkpoints override them, and the override
    belongs to the checkpoint, so it is recorded per model in
    :mod:`polyact.models` rather than assumed here.
    """

    factor: int = 28
    min_pixels: int = 4 * 28 * 28
    max_pixels: int = 16384 * 28 * 28

    def __post_init__(self) -> None:
        if self.factor <= 0:
            raise ValueError(f"resize factor must be positive, got {self.factor}")
        if self.max_pixels < self.min_pixels:
            raise ValueError(
                f"max_pixels {self.max_pixels} is below min_pixels {self.min_pixels}"
            )

    def size(self, screen: Screen) -> tuple[int, int]:
        """``(width, height)`` of the image the model actually saw."""
        height, width = smart_resize(
            screen.height, screen.width, self.factor, self.min_pixels, self.max_pixels
        )
        return width, height


# The widest aspect ratio the reference implementation accepts.
MAX_RATIO = 200


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 4 * 28 * 28,
    max_pixels: int = 16384 * 28 * 28,
) -> tuple[int, int]:
    """The resized ``(height, width)`` a Qwen-style processor produces.

    A transcription of ``smart_resize`` in ``qwen_vl_utils/vision_process.py``,
    which ``ui_tars/action_parser.py`` repeats line for line. Height comes
    first in the arguments and in the result, as it does there.

    The rounding is the reference's, deliberately. ``round`` here is Python's,
    which sends an exact half to the even neighbour: 42 / 28 is 1.5 and rounds
    to 2, 70 / 28 is 2.5 and also rounds to 2. A port that rounds half up —
    JavaScript's ``Math.round`` does — disagrees on exactly those sizes, by one
    whole factor, and the conformance vectors carry cases for it.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


# What Fara-7B's default 1440x900 viewport resizes to: 51 by 32 patches of 28.
# It is the right grid at that viewport only. Fara's reference agent calls
# smart_resize on whatever viewport it has, so at any other size use
# CoordinateSpace.RESIZED_PIXEL, which is what polyact.models registers.
FARA_GRID = FixedGrid(width=1428, height=896, patch=28)


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def as_number(value: object) -> float | None:
    """One number, from whatever a provider put in a numeric field.

    Accepts a number, or a string holding exactly one. A string holding two is
    not a number and is refused here — :func:`as_point` is where a pair belongs.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _finite(value)
    if isinstance(value, str):
        found = _NUMBER.findall(value)
        return _finite(found[0]) if len(found) == 1 else None
    return None


def _finite(value: object) -> float | None:
    """The value as a float, or ``None`` if it is not a finite number.

    JSON parsers accept ``NaN``, ``Infinity`` and ``1e400``, and a model can
    write any of them. None is a position on a screen, and each one raises when
    it is rounded to a pixel, so they are refused where they are read. An
    integer too large to be a float is refused the same way.
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (OverflowError, ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def as_point(value: object) -> tuple[float, float] | None:
    """A point, from whatever a provider put in a coordinate field.

    This is the library's whole argument applied to one field. Providers do not
    agree on how to spell a point and their disagreements do not raise — a model
    trained to emit ``coordinate: [412, 233]``, handed a schema asking for named
    ``x`` and ``y``, will reach for its own format and produce ``"349, 85"`` in a
    single field. That happened in a real evaluation run: the harness refused it,
    replied that it needed x and y, and the model — which could see that it had
    sent x — re-sent the identical call until its turn budget ran out.

    Refusing was the wrong instinct. The field is a coordinate field; a
    coordinate field carrying exactly two numbers has one reading, and declining
    to take it scores a model down for a formatting slip nobody would misread.

    What is still refused is genuine ambiguity, because guessing there would be
    the library inventing an intent instead of normalising an expressed one:

        [412, 233]      -> (412.0, 233.0)
        (412, 233)      -> (412.0, 233.0)
        "412, 233"      -> (412.0, 233.0)
        "(412, 233)"    -> (412.0, 233.0)
        "412 233"       -> (412.0, 233.0)
        "x=412, y=233"  -> (412.0, 233.0)
        412             -> None   a scalar is not a pair
        "412"           -> None   one number is not a pair
        "1, 2, 3"       -> None   which two?
        []              -> None

    Callers that normalise a value should record that they did. A trace showing
    what the model sent and what it was read as stays checkable; one that
    silently rewrites the model's output does not.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            return None
        first, second = as_number(value[0]), as_number(value[1])
        return (first, second) if first is not None and second is not None else None

    if isinstance(value, str):
        found = _NUMBER.findall(value)
        if len(found) == 2:
            first, second = _finite(found[0]), _finite(found[1])
            return (first, second) if first is not None and second is not None else None

    return None


def to_pixels(
    point: tuple[float, float],
    space: CoordinateSpace,
    screen: Screen,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> tuple[int, int]:
    """Convert a model-emitted point into real screen pixels.

    Always clamps into the screen. A model that emits 1000 on a 0-1000 axis
    means "the far edge", and the far edge of a 1920px screen is pixel 1919,
    not 1920. Handing 1920 to a click driver is an off-by-one that lands
    outside the viewport.
    """
    x, y = point

    if space == CoordinateSpace.PIXEL:
        px, py = x, y
    elif space == CoordinateSpace.NORMALIZED_1000:
        px = x / 1000.0 * screen.width
        py = y / 1000.0 * screen.height
    elif space == CoordinateSpace.NORMALIZED_999:
        px = x / 999.0 * screen.width
        py = y / 999.0 * screen.height
    elif space == CoordinateSpace.FIXED_GRID:
        if grid is None:
            raise ValueError("FIXED_GRID conversion requires a grid")
        px = x / grid.width * screen.width
        py = y / grid.height * screen.height
    elif space == CoordinateSpace.RESIZED_PIXEL:
        if resize is None:
            raise ValueError("RESIZED_PIXEL conversion requires a resize")
        seen_width, seen_height = resize.size(screen)
        px = x / seen_width * screen.width
        py = y / seen_height * screen.height
    elif space == CoordinateSpace.NORMALIZED_1:
        px = x * screen.width
        py = y * screen.height
    else:  # pragma: no cover - enum is exhaustive
        raise ValueError(f"unknown coordinate space {space}")

    return (
        _clamp(round(px), 0, screen.width - 1),
        _clamp(round(py), 0, screen.height - 1),
    )


def from_pixels(
    point: tuple[int, int],
    space: CoordinateSpace,
    screen: Screen,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> tuple[float, float]:
    """Inverse of :func:`to_pixels`, used to render a golden action back into
    whatever space a given model speaks so that traces stay comparable."""
    x, y = point

    if space == CoordinateSpace.PIXEL:
        return float(x), float(y)
    if space == CoordinateSpace.NORMALIZED_1000:
        return x / screen.width * 1000.0, y / screen.height * 1000.0
    if space == CoordinateSpace.NORMALIZED_999:
        return x / screen.width * 999.0, y / screen.height * 999.0
    if space == CoordinateSpace.FIXED_GRID:
        if grid is None:
            raise ValueError("FIXED_GRID conversion requires a grid")
        return x / screen.width * grid.width, y / screen.height * grid.height
    if space == CoordinateSpace.RESIZED_PIXEL:
        if resize is None:
            raise ValueError("RESIZED_PIXEL conversion requires a resize")
        seen_width, seen_height = resize.size(screen)
        return x / screen.width * seen_width, y / screen.height * seen_height
    if space == CoordinateSpace.NORMALIZED_1:
        return x / screen.width, y / screen.height
    raise ValueError(f"unknown coordinate space {space}")  # pragma: no cover


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))
