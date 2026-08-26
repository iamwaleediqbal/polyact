"""OpenAI Responses API computer-use output.

Shape::

    {"output": [{"type": "computer_call",
                 "call_id": "call_abc",
                 "action": {"type": "click", "button": "left", "x": 412, "y": 233},
                 "pending_safety_checks": [...]}]}

Coordinates are screenshot pixels. ``call_id`` must be echoed back on the next
turn or the API rejects the request, so it is carried, not dropped.
"""

from __future__ import annotations

from ..coordinates import CoordinateSpace, Screen, as_number, as_point, to_pixels
from ..schema import ActionType, NormalizedAction

_TYPES = {
    "click": ActionType.CLICK,
    "double_click": ActionType.DOUBLE_CLICK,
    "type": ActionType.TYPE,
    "keypress": ActionType.KEY,
    "scroll": ActionType.SCROLL,
    "drag": ActionType.DRAG,
    "move": ActionType.MOVE,
    "wait": ActionType.WAIT,
    "screenshot": ActionType.SCREENSHOT,
}


def _named(source: dict, first: str, second: str) -> tuple[float, float] | None:
    """Both coordinates, or neither."""
    a, b = as_number(source.get(first)), as_number(source.get(second))
    return (a, b) if a is not None and b is not None else None


def parse_openai_responses(payload: dict, screen: Screen) -> list[NormalizedAction]:
    actions: list[NormalizedAction] = []
    for item in payload.get("output", []):
        if item.get("type") != "computer_call":
            continue
        action = item.get("action") or {}
        name = action.get("type", "")
        kind = _TYPES.get(name, ActionType.UNKNOWN)

        point = None
        # Named x and y, or a single field carrying the pair. `float(...)` on a
        # raw field raised ValueError the moment a model sent a string; a
        # provider parser that throws turns a model's formatting slip into an
        # exception the harness reports as infrastructure.
        raw_point = as_point(action.get("x")) or _named(action, "x", "y")
        if raw_point:
            point = to_pixels(raw_point, CoordinateSpace.PIXEL, screen)

        end_point = None
        path = action.get("path") or []
        if kind is ActionType.DRAG and len(path) >= 2:
            start = _named(path[0], "x", "y")
            finish = _named(path[-1], "x", "y")
            if start and finish:
                raw_point = start
                point = to_pixels(start, CoordinateSpace.PIXEL, screen)
                end_point = to_pixels(finish, CoordinateSpace.PIXEL, screen)

        metadata = {}
        if action.get("button"):
            metadata["button"] = action["button"]
            if action["button"] == "right" and kind is ActionType.CLICK:
                kind = ActionType.RIGHT_CLICK
        if item.get("pending_safety_checks"):
            # Surfaced rather than swallowed: the API will not accept the next
            # turn until these are acknowledged, and an agent that silently
            # acknowledges safety checks is not one you want in a benchmark.
            metadata["pending_safety_checks"] = item["pending_safety_checks"]

        actions.append(
            NormalizedAction(
                type=kind,
                provider="openai",
                raw_name=name,
                call_id=item.get("call_id"),
                point=point,
                end_point=end_point,
                raw_point=raw_point,
                space=CoordinateSpace.PIXEL,
                text=action.get("text"),
                keys=tuple(action.get("keys", ())),
                scroll=(
                    (action.get("scroll_x", 0), action.get("scroll_y", 0))
                    if kind is ActionType.SCROLL
                    else None
                ),
                metadata=metadata,
            )
        )
    return actions
