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
            normalized = name in NORMALIZED_COORDINATE_ACTIONS
            space = (
                CoordinateSpace.NORMALIZED_1000 if normalized else CoordinateSpace.PIXEL
            )

            point = raw_point = end_point = None
            if normalized and args.get("x") is not None:
                raw_point = (float(args["x"]), float(args["y"]))
                point = to_pixels(raw_point, space, screen)
            if normalized and args.get("destination_x") is not None:
                end_point = to_pixels(
                    (float(args["destination_x"]), float(args["destination_y"])), space, screen
                )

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
                    metadata={
                        k: v
                        for k, v in args.items()
                        if k
                        not in {
                            "x",
                            "y",
                            "destination_x",
                            "destination_y",
                            "text",
                            "keys",
                            "direction",
                            "scroll_amount",
                        }
                    },
                )
            )
    return actions


_DIR = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _scroll(args: dict) -> tuple[int, int]:
    dx, dy = _DIR.get(args.get("direction", "down"), (0, 1))
    amount = int(args.get("scroll_amount", 1) or 1)
    return dx * amount, dy * amount
