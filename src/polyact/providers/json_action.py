"""A bare JSON action, with no tool-call wrapper around it.

Some checkpoints are prompted to answer with nothing but an object::

    {"action": "click_absolute", "x": 947, "y": 338}

Holo answers this way, and so does ShowUI, which writes a Python dict rather
than JSON. A localisation model may answer with only the position,
``{"x": 552, "y": 404}``; that is read as a click, and
``metadata["implied_action"]`` records that the model did not say so itself.

One response can hold several actions: a JSON array, or ShowUI's objects
separated by commas with no brackets around them. Each becomes its own action.

ShowUI puts whatever the action needs in one field, ``value``: the text for
``INPUT``, the answer for ``ANSWER``, the direction for ``SCROLL``. An action
with a start and an end writes ``position`` as two points,
``[[x1, y1], [x2, y2]]``. That is a path and not a box, and reading it as a box
would report a drag from its midpoint to nowhere.
"""

from __future__ import annotations

import json
import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import ActionType, NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import quiet_literal

_LANGUAGE = re.compile(r"\w*")
_CLICK = re.compile(r"\bClick\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def parse_json_actions(
    text: str,
    screen: Screen,
    *,
    space: CoordinateSpace,
    provider: str = "json",
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    frame = Frame(screen, space, grid, resize)
    text = (text or "").strip()
    text = _inside_fence(text)

    start, end = text.find("{"), text.rfind("}")
    if start == -1:
        # Holo1's localisation prompt asks for `Click(x, y)` instead of JSON.
        click = _CLICK.search(text)
        if click:
            args = {"x": float(click.group(1)), "y": float(click.group(2))}
            return [action_from_call("click", args, frame, provider)]
        return []

    source = text[start : end + 1] if end > start else text[start:]
    # An array is read whole. Cut at the outermost braces, `[{...}, 7]` loses
    # its last element and nothing says so.
    open_list, close_list = text.find("["), text.rfind("]")
    if -1 < open_list < start and close_list > end > start:
        found, value = _read(text[open_list : close_list + 1])
        if not found:
            found, value = _read(source)
    else:
        found, value = _read(source)
    if not found:
        return [unknown(provider, "<unparseable>", value, raw_action=source[:500])]

    items = list(value) if isinstance(value, (list, tuple)) else [value]
    actions: list[NormalizedAction] = []
    for item in items:
        if not isinstance(item, dict):
            actions.append(unknown(provider, "<unparseable>", "action is not an object",
                                   raw_action=str(item)[:500]))
            continue
        extra: dict = {}
        # {"note": ..., "thought": ..., "action": {"action": "click_element", ...}}
        if isinstance(item.get("action"), dict):
            extra = {k: v for k, v in item.items() if k != "action"}
            item = item["action"]
        name = ""
        if not isinstance(item.get("action"), str) and not isinstance(item.get("action_type"), str):
            if "x" in item and "y" in item:
                name, extra["implied_action"] = "click", True
        item, types = _showui(item)
        actions.append(action_from_call(name, item, frame, provider, types=types,
                                        metadata=extra))
    return actions


def _inside_fence(text: str) -> str:
    """The body of the first closed code fence, or the text unchanged.

    Found with two string searches. As one lazy pattern with whitespace on both
    sides of the body, an opening fence followed by 10 kB of blank lines and no
    closing fence took over a second.
    """
    opened = text.find("```")
    if opened == -1:
        return text
    closed = text.find("```", opened + 3)
    if closed == -1:
        return text
    body_start = _LANGUAGE.match(text, opened + 3).end()
    return text[body_start:closed].strip()


def _read(source: str) -> tuple[bool, object]:
    """The value in ``source``, as JSON or as a Python literal.

    Tried as written and then with brackets around it, because several objects
    separated by commas are a list whose brackets the model left off. Returns
    ``(False, reason)`` when nothing reads.
    """
    reason = "not JSON"
    for candidate in (source, f"[{source}]"):
        try:
            return True, json.loads(candidate)
        except (ValueError, RecursionError) as exc:
            if candidate is source:
                reason = str(exc)
        try:
            return True, quiet_literal(candidate)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
    return False, reason


# ShowUI's names that the shared table has no word for, or reads differently.
# SELECT picks an option by its `value`; it is not a drag and not a plain click,
# so it is left UNKNOWN with its position and value instead of guessed at.
_SHOWUI_TYPES = {
    "input": ActionType.TYPE,
    "enter": ActionType.KEY,
    "select": ActionType.UNKNOWN,
    "select_text": ActionType.DRAG,
}


def _showui(item: dict) -> tuple[dict, dict | None]:
    """Spread ShowUI's ``value`` and two-point ``position`` into named fields."""
    if "value" not in item or not isinstance(item.get("action"), str):
        return item, None
    item = dict(item)
    action = item["action"].lower()
    value = item["value"]

    position = item.get("position")
    if (
        isinstance(position, (list, tuple))
        and len(position) == 2
        and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in position)
    ):
        item["start_coordinate"], item["end_coordinate"] = list(position[0]), list(position[1])
        del item["position"]

    if isinstance(value, str):
        if action in ("input", "answer"):
            item["text"] = item.pop("value")
        elif action == "scroll":
            item["direction"] = item.pop("value")
    if action == "enter":
        item["keys"] = ["enter"]
    if item.get("value", "") is None:
        del item["value"]
    if item.get("position", "") is None:
        del item["position"]
    return item, _SHOWUI_TYPES
