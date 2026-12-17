"""Gemini computer-use function calls.

Two envelopes carry the same calls. ``generateContent``::

    {"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "click_at", "args": {"x": 412, "y": 233}}}
    ]}}]}

and the Interactions API::

    {"steps": [{"type": "function_call", "id": "call_1", "name": "click",
                "arguments": {"x": 450, "y": 120, "intent": "..."}}]}

There are also two vocabularies. Gemini 2.5 and the Gemini 3 previews use
``click_at``, ``type_text_at``, ``key_combination``. Gemini 3.5 Flash and later
use ``click``, ``type``, ``hotkey``, each with an ``intent`` argument.

Every coordinate is on a 0-1000 grid, whatever the function is called. An
earlier version of this parser decided that from the ``_at`` suffix, which the
newer names do not have: a ``click`` from a current model was read as pixels
and landed in the top-left corner of the screen, with nothing raised anywhere.
"""

from __future__ import annotations

from dataclasses import replace

from ..coordinates import CoordinateSpace, Screen, as_number
from ..schema import ActionType, NormalizedAction
from ._common import Frame, action_from_call, as_dict, as_list, unknown

_TYPES = {"type": ActionType.TYPE, "move": ActionType.MOVE}


def _calls(payload: dict):
    """Every function call in either envelope, as ``(name, args, id)``."""
    payload = as_dict(payload)
    contents = [as_dict(c).get("content") for c in as_list(payload.get("candidates"))]
    # Vertex's guide prints one candidate's content on its own.
    contents.append(payload.get("content"))
    for content in contents:
        for part in as_list(as_dict(content).get("parts")):
            part = as_dict(part)
            call = part.get("functionCall") or part.get("function_call")
            if isinstance(call, dict):
                yield _name(call.get("name")), call.get("args"), call.get("id")
    for step in as_list(payload.get("steps")) or as_list(payload.get("outputs")):
        if isinstance(step, dict) and step.get("type") == "function_call":
            yield _name(step.get("name")), step.get("arguments"), step.get("id")


def _name(value: object) -> str:
    return value if isinstance(value, str) else ""


def parse_gemini(payload: dict, screen: Screen) -> list[NormalizedAction]:
    frame = Frame(screen, CoordinateSpace.NORMALIZED_1000)
    actions: list[NormalizedAction] = []
    for name, args, call_id in _calls(payload):
        if args is None:
            args = {}
        if not isinstance(args, dict):
            actions.append(unknown("gemini", name or "<unnamed>", "args is not an object",
                                   arguments=args))
            continue
        args = dict(args)

        # `magnitude` is on the same 0-1000 grid as the coordinates and the
        # reference client converts it along the axis being scrolled.
        # `magnitude_in_pixels` is taken at its name.
        magnitude = as_number(args.get("magnitude"))
        in_pixels = as_number(args.get("magnitude_in_pixels"))

        action = action_from_call(name, args, frame, "gemini", call_id=call_id, types=_TYPES)

        if action.type is ActionType.SCROLL and action.scroll is not None:
            dx, dy = action.scroll
            if action.metadata.get("scroll_unit") == "direction":
                distance = None
                if in_pixels is not None:
                    distance = int(in_pixels)
                    action.metadata.pop("magnitude_in_pixels", None)
                elif magnitude is not None:
                    axis = screen.width if dx else screen.height
                    distance = round(magnitude / 1000.0 * axis)
                    action.metadata.pop("magnitude", None)
                    action.metadata["raw_magnitude"] = magnitude
                if distance is not None:
                    action.scroll = (dx * distance, dy * distance)
                    action.metadata["scroll_unit"] = "pixels"

        if action.raw_point is None:
            # A function that takes no point is not "in" a coordinate space.
            action = replace(action, space=CoordinateSpace.PIXEL)
        actions.append(action)
    return actions
