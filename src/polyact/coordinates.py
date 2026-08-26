"""Coordinate space conversion.

The single most under-documented incompatibility between computer-use models is
that they do not agree on what a coordinate means.

* OpenAI and Anthropic emit **screenshot pixels**. If you sent a 1920x1080
  screenshot, ``(960, 540)`` is the middle.
* Gemini and most Qwen-family computer-use checkpoints emit a **0-1000
  normalised** value on each axis, independent of the real resolution.
* Some small checkpoints (Fara-7B is the one that made this necessary here)
  are trained against a **fixed canvas** and always answer in that canvas'
  coordinates no matter what you actually sent them.

Getting this wrong does not raise. It produces an agent that clicks slightly
off, or clicks the top-left eighth of the screen forever, and every downstream
metric silently degrades. So conversion is explicit and always ends in real
screen pixels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class CoordinateSpace(str, Enum):
    """The three spaces a computer-use model answers in.

    A ``str`` enum on purpose: it serialises into a trace as its own name, and
    callers can pass the plain string. Comparisons below are ``==`` rather than
    ``is`` for that second reason — ``to_pixels(p, "pixel", screen)`` reads as
    obviously correct and, under ``is``, silently fell through to "unknown
    coordinate space".
    """

    PIXEL = "pixel"
    NORMALIZED_1000 = "normalized_1000"
    FIXED_GRID = "fixed_grid"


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


# Fara-7B always answers in this canvas. 1428/28 = 51 patches, 896/28 = 32 patches.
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
        return float(value)
    if isinstance(value, str):
        found = _NUMBER.findall(value)
        return float(found[0]) if len(found) == 1 else None
    return None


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
            return float(found[0]), float(found[1])

    return None


def to_pixels(
    point: tuple[float, float],
    space: CoordinateSpace,
    screen: Screen,
    grid: FixedGrid | None = None,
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
    elif space == CoordinateSpace.FIXED_GRID:
        if grid is None:
            raise ValueError("FIXED_GRID conversion requires a grid")
        px = x / grid.width * screen.width
        py = y / grid.height * screen.height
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
) -> tuple[float, float]:
    """Inverse of :func:`to_pixels`, used to render a golden action back into
    whatever space a given model speaks so that traces stay comparable."""
    x, y = point

    if space == CoordinateSpace.PIXEL:
        return float(x), float(y)
    if space == CoordinateSpace.NORMALIZED_1000:
        return x / screen.width * 1000.0, y / screen.height * 1000.0
    if space == CoordinateSpace.FIXED_GRID:
        if grid is None:
            raise ValueError("FIXED_GRID conversion requires a grid")
        return x / screen.width * grid.width, y / screen.height * grid.height
    raise ValueError(f"unknown coordinate space {space}")  # pragma: no cover


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))
