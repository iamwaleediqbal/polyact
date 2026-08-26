"""Gemini computer-use function calls.

Shape::

    {"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "click_at", "args": {"x": 412, "y": 233}}}
    ]}}]}

Coordinates are 0-1000 on each axis, independent of the screenshot you sent.
Not every function is coordinate-bearing, so the space is decided per function
name rather than per provider. Treating the whole provider as normalised is the
bug that makes ``scroll_document`` scroll by a fraction of a pixel.
"""

from __future__ import annotations

from ..coordinates import CoordinateSpace, Screen, to_pixels
from ..schema import ActionType, NormalizedAction

_TYPES = {
    "click_at": ActionType.CLICK,
    "double_click_at": ActionType.DOUBLE_CLICK,
    "type_text_at": ActionType.TYPE,
    "key_combination": ActionType.KEY,
    "scroll_document": ActionType.SCROLL,
    "scroll_at": ActionType.SCROLL,
    "drag_and_drop": ActionType.DRAG,
    "hover_at": ActionType.MOVE,
    "wait_5_seconds": ActionType.WAIT,
    "navigate": ActionType.NAVIGATE,
    "open_web_browser": ActionType.NAVIGATE,
}

# Only these carry 0-1000 values. Everything else is a plain argument.
NORMALIZED_COORDINATE_ACTIONS = {
    "click_at",
    "double_click_at",
    "type_text_at",
    "scroll_at",
    "drag_and_drop",
    "hover_at",
}


_ALWAYS_CONSUMED = frozenset({"text", "keys", "direction", "scroll_amount"})


def _consumed(has_point: bool, has_end: bool) -> frozenset[str]:
    """Argument names already represented by a typed field on the action."""
    names = set(_ALWAYS_CONSUMED)
    if has_point:
        names |= {"x", "y"}
    if has_end:
        names |= {"destination_x", "destination_y"}
    return frozenset(names)


def _pair(args: dict, first: str, second: str) -> tuple[float, float] | None:
    """Both coordinates, or neither. Never one of them and a KeyError."""
    a, b = args.get(first), args.get(second)
    if a is None or b is None:
        return None
    try:
        return float(a), float(b)
    except (TypeError, ValueError):
        return None


def parse_gemini(payload: dict, screen: Screen) -> list[NormalizedAction]:
    actions: list[NormalizedAction] = []
    for candidate in payload.get("candidates", []):
        for part in (candidate.get("content") or {}).get("parts", []):
            call = part.get("functionCall")
            if not call:
                continue
            name = call.get("name", "")
            args = call.get("args") or {}
            kind = _TYPES.get(name, ActionType.UNKNOWN)
            # The list, plus Gemini's own naming convention as a fallback.
            #
            # A hard-coded allow-list is right until Google adds a function to
            # it. `triple_click_at` would arrive carrying 0-1000 values like
            # every one of its siblings, miss the list, and be read as pixels —
            # every click landing in the top-left corner of the screen, with
            # nothing raised anywhere. `_at` is the suffix Google puts on
            # exactly the functions that take a normalised point, so the
            # convention catches the next one before anyone has to notice.
            normalized = name in NORMALIZED_COORDINATE_ACTIONS or name.endswith("_at")
            space = (
                CoordinateSpace.NORMALIZED_1000 if normalized else CoordinateSpace.PIXEL
            )

            # Both halves of the pair are checked, not just the first. A
            # half-formed call — `x` present, `y` missing — used to raise
            # KeyError out of the parser, which is the "a model failure logged
            # as infrastructure" bug this library exists to prevent.
            raw_point = _pair(args, "x", "y")
            end_raw = _pair(args, "destination_x", "destination_y")
            point = to_pixels(raw_point, space, screen) if raw_point else None
            end_point = to_pixels(end_raw, space, screen) if end_raw else None

            keys: tuple[str, ...] = ()
            if kind is ActionType.KEY:
                raw_keys = args.get("keys")
                keys = tuple(raw_keys) if isinstance(raw_keys, list) else tuple(
                    str(raw_keys).split("+")
                ) if raw_keys else ()

            actions.append(
                NormalizedAction(
                    type=kind,
                    provider="gemini",
                    raw_name=name,
                    call_id=None,  # Gemini does not issue call ids
                    point=point,
                    end_point=end_point,
                    raw_point=raw_point,
                    space=space,
                    text=args.get("text"),
                    keys=keys,
                    scroll=_scroll(args) if kind is ActionType.SCROLL else None,
                    # Coordinates are excluded only when they were actually
                    # turned into a point. A function this parser does not
                    # recognise used to lose its x and y in both places at
                    # once — no point, and stripped from metadata as well — so
                    # the numbers the model sent vanished without a trace.
                    metadata={
                        k: v
                        for k, v in args.items()
                        if k not in _consumed(raw_point is not None, end_raw is not None)
                    },
                )
            )
    return actions


_DIR = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _scroll(args: dict) -> tuple[int, int]:
    dx, dy = _DIR.get(args.get("direction", "down"), (0, 1))
    amount = int(args.get("scroll_amount", 1) or 1)
    return dx * amount, dy * amount
