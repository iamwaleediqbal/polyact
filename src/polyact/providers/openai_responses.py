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

from ..coordinates import CoordinateSpace, Screen, to_pixels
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


def parse_openai_responses(payload: dict, screen: Screen) -> list[NormalizedAction]:
    actions: list[NormalizedAction] = []
    for item in payload.get("output", []):
        if item.get("type") != "computer_call":
            continue
        action = item.get("action") or {}
        name = action.get("type", "")
        kind = _TYPES.get(name, ActionType.UNKNOWN)

        point = None
        raw_point = None
        if action.get("x") is not None and action.get("y") is not None:
            raw_point = (float(action["x"]), float(action["y"]))
            point = to_pixels(raw_point, CoordinateSpace.PIXEL, screen)

        end_point = None
        path = action.get("path") or []
        if kind is ActionType.DRAG and len(path) >= 2:
            raw_point = (float(path[0]["x"]), float(path[0]["y"]))
            point = to_pixels(raw_point, CoordinateSpace.PIXEL, screen)
            end_point = to_pixels(
                (float(path[-1]["x"]), float(path[-1]["y"])), CoordinateSpace.PIXEL, screen
            )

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
