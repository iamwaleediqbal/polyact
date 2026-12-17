"""A bare JSON action, with no tool-call wrapper around it.

Some checkpoints are prompted to answer with nothing but an object::

    {"action": "click_absolute", "x": 947, "y": 338}

Holo answers this way, and so does ShowUI, which writes a Python dict rather
than JSON. A localisation model may answer with only the position,
``{"x": 552, "y": 404}``; that is read as a click, and
``metadata["implied_action"]`` records that the model did not say so itself.
"""

from __future__ import annotations

import ast
import json
import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import NormalizedAction
from ._common import Frame, action_from_call, unknown

_FENCE = re.compile(r"```(?:\w+)?\s*(.*?)\s*```", re.DOTALL)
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
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)

    start, end = text.find("{"), text.rfind("}")
    if start == -1:
        # Holo1's localisation prompt asks for `Click(x, y)` instead of JSON.
        click = _CLICK.search(text)
        if click:
            args = {"x": float(click.group(1)), "y": float(click.group(2))}
            return [action_from_call("click", args, frame, provider)]
        return []

    source = text[start : end + 1] if end > start else text[start:]
    try:
        value = json.loads(source)
    except json.JSONDecodeError as exc:
        try:
            value = ast.literal_eval(source)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return [unknown(provider, "<unparseable>", str(exc), raw_action=source[:500])]

    items = value if isinstance(value, list) else [value]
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
        actions.append(action_from_call(name, item, frame, provider, metadata=extra))
    return actions
