"""Anthropic Messages API computer tool output.

Shape::

    {"content": [{"type": "tool_use", "id": "toolu_1", "name": "computer",
                  "input": {"action": "left_click", "coordinate": [412, 233]}}]}

Coordinates are screenshot pixels, delivered as a two-element array rather than
named x/y. ``id`` has to come back as ``tool_use_id`` on the following turn;
sending an id the API did not issue returns a 400, so it is carried through.
"""

from __future__ import annotations

from ..coordinates import CoordinateSpace, Screen, as_point, to_pixels
from ..schema import ActionType, NormalizedAction

_TYPES = {
    "left_click": ActionType.CLICK,
    "double_click": ActionType.DOUBLE_CLICK,
    "right_click": ActionType.RIGHT_CLICK,
    "type": ActionType.TYPE,
    "key": ActionType.KEY,
    "scroll": ActionType.SCROLL,
    "left_click_drag": ActionType.DRAG,
    "mouse_move": ActionType.MOVE,
    "wait": ActionType.WAIT,
    "screenshot": ActionType.SCREENSHOT,
}


def parse_anthropic(payload: dict, screen: Screen) -> list[NormalizedAction]:
    actions: list[NormalizedAction] = []
    for block in payload.get("content", []):
        if block.get("type") != "tool_use":
            continue
        data = block.get("input") or {}
        name = data.get("action", block.get("name", ""))
        kind = _TYPES.get(name, ActionType.UNKNOWN)

        point = raw_point = None
        # Normally `[412, 233]`. Read through as_point so a model that spelled
        # its own format wrong — a string, a tuple — is still understood.
        coordinate = data.get("coordinate")
        raw_point = as_point(coordinate)
        if raw_point:
            point = to_pixels(raw_point, CoordinateSpace.PIXEL, screen)

        end_point = None
        if data.get("start_coordinate") and coordinate:
            # left_click_drag reverses the sense: start_coordinate is the
            # origin and coordinate is the destination.
            start = as_point(data["start_coordinate"])
            finish = as_point(coordinate)
            if start and finish:
                raw_point = start
                point = to_pixels(start, CoordinateSpace.PIXEL, screen)
                end_point = to_pixels(finish, CoordinateSpace.PIXEL, screen)

        keys: tuple[str, ...] = ()
        if kind is ActionType.KEY and data.get("text"):
            # Anthropic sends key chords through `text` as xdotool syntax,
            # eg "ctrl+shift+t". Splitting here means downstream never has to
            # know which provider used which field for a keypress.
            keys = tuple(data["text"].split("+"))

        actions.append(
            NormalizedAction(
                type=kind,
                provider="anthropic",
                raw_name=name,
                call_id=block.get("id"),
                point=point,
                end_point=end_point,
                raw_point=raw_point,
                space=CoordinateSpace.PIXEL,
                text=data.get("text") if kind is ActionType.TYPE else None,
                keys=keys,
                scroll=_scroll(data) if kind is ActionType.SCROLL else None,
                metadata={k: v for k, v in data.items() if k not in _KNOWN},
            )
        )
    return actions


_DIR = {"up": -1, "down": 1, "left": -1, "right": 1}
_KNOWN = {
    "action",
    "coordinate",
    "start_coordinate",
    "text",
    "scroll_amount",
    "scroll_direction",
}


def _scroll(data: dict) -> tuple[int, int]:
    amount = int(data.get("scroll_amount", 0) or 0)
    direction = data.get("scroll_direction")
    if direction in ("up", "down"):
        return (0, amount * _DIR[direction])
    if direction in ("left", "right"):
        return (amount * _DIR[direction], 0)
    return (0, 0)
