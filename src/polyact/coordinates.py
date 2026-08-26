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
