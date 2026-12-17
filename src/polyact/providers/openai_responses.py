"""OpenAI Responses API computer-use output.

Two shapes share one item type. The current ``computer`` tool batches::

    {"output": [{"type": "computer_call", "call_id": "call_002",
                 "actions": [{"type": "click", "button": "left", "x": 405, "y": 157},
                             {"type": "type", "text": "penguin"}],
                 "status": "completed"}]}

The older ``computer_use_preview`` tool carries one ``action`` in the same
place. A parser that reads only ``action`` returns nothing at all for a current
model, and a turn with no actions is indistinguishable from a model that
narrated instead of acting.

Coordinates are pixels of the screenshot that was sent. ``call_id`` must be
echoed back on the next turn or the API rejects the request, so it is carried
on every action of a batch.
"""

from __future__ import annotations

import json

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import ActionType, NormalizedAction
from ._common import action_from_call, as_dict, as_list, frame_for, read_point, unknown

_BUTTONS = {
    "right": ActionType.RIGHT_CLICK,
    "wheel": ActionType.MIDDLE_CLICK,
    "back": ActionType.BACK,
    "forward": ActionType.FORWARD,
}
_TYPES = {"click": ActionType.CLICK, "keypress": ActionType.KEY}


def parse_openai_responses(
    payload: dict,
    screen: Screen,
    image: Screen | None = None,
    space: CoordinateSpace = CoordinateSpace.PIXEL,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    """Actions from a Responses API payload.

    ``image`` is the size of the screenshot that was sent, when it was
    downscaled from ``screen``. ``space`` applies to plain ``function_call``
    items, which is how a model without the native tool answers through this
    API; the native ``computer_call`` is always screenshot pixels.
    """
    native = frame_for(screen, CoordinateSpace.PIXEL, image=image)
    custom = frame_for(screen, space, grid, resize, image)
    actions: list[NormalizedAction] = []

    for item in as_list(as_dict(payload).get("output")):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call":
            actions.append(_function_call(item, custom))
            continue
        if item.get("type") != "computer_call":
            continue

        batch = item.get("actions")
        if not isinstance(batch, list):
            batch = [item["action"]] if item.get("action") is not None else []
        for index, action in enumerate(batch):
            extra: dict = {}
            if len(batch) > 1:
                extra["action_index"] = index
            if item.get("pending_safety_checks"):
                # Surfaced rather than swallowed: the API will not accept the
                # next turn until these are acknowledged, and an agent that
                # silently acknowledges safety checks is not one you want in a
                # benchmark.
                extra["pending_safety_checks"] = item["pending_safety_checks"]
            actions.append(_computer_action(action, item.get("call_id"), native, extra))
    return actions


def _computer_action(action: object, call_id, frame, extra: dict) -> NormalizedAction:
    if not isinstance(action, dict):
        return unknown("openai", "<malformed>", "action is not an object", action=action, **extra)
    args = dict(action)
    name = args.pop("type", "") or ""
    types = dict(_TYPES)

    if name == "click" and isinstance(args.get("button"), str) and args["button"] in _BUTTONS:
        types["click"] = _BUTTONS[args["button"]]

    # `keys` on a mouse action are modifiers held during it, not a keypress.
    if name != "keypress" and "keys" in args:
        args["modifiers"] = args.pop("keys")

    path = args.get("path")
    if name == "drag" and isinstance(path, list) and len(path) >= 2:
        # Documented as {x, y} objects; the official helper also accepts pairs.
        start, finish = _path_point(path[0]), _path_point(path[-1])
        if start and finish:
            args["start_coordinate"], args["end_coordinate"] = list(start), list(finish)

    return action_from_call(
        name, args, frame, "openai", call_id=call_id, types=types, metadata=extra
    )


def _path_point(item: object):
    if isinstance(item, dict):
        return read_point([item.get("x"), item.get("y")])[0]
    return read_point(item)[0]


def _function_call(item: dict, frame) -> NormalizedAction:
    name = item.get("name") or ""
    raw = item.get("arguments")
    if isinstance(raw, str):
        try:
            args = json.loads(raw)
        except (json.JSONDecodeError, RecursionError) as exc:
            return unknown("openai", name or "<unnamed>", str(exc), raw_arguments=raw[:500])
    else:
        args = raw if raw is not None else {}
    return action_from_call(name, args, frame, "openai", call_id=item.get("call_id"))
