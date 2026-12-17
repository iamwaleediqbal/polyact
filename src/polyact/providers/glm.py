"""GLM-4.1V and GLM-4.5V GUI agent output.

Two shapes, chosen by the prompt. The desktop agent answers with a call, and
despite the argument's name the value is a point::

    Action: left_click(start_box='[162, 212]', element_info='Transform option')

The mobile agent answers with a JSON object, and there the value is a box::

    Action: {"action_type": "click", "box_2d": [[xmin, ymin, xmax, ymax]]}

Either may arrive wrapped in ``<|begin_of_box|>`` and ``<|end_of_box|>``, which
in this mode mark the action rather than a box. A box becomes its centre point
and the box itself is kept in ``metadata["raw_box"]``.

Coordinates are thousandths of the screenshot's width and height.
"""

from __future__ import annotations

import ast
import json
import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import CallError, parse_call

_TOKENS = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.DOTALL)
_ACTION = re.compile(r"Action\s*:\s*(.*?)(?=\n\s*Memory\s*:|\Z)", re.DOTALL)
_CALL = re.compile(r"[\w_]+\([^)]*\)")
_WORDS = {"WAIT": ("wait", {}), "DONE": ("done", {"status": "success"}),
          "FAIL": ("fail", {})}


def parse_glm(
    text: str,
    screen: Screen,
    space: CoordinateSpace = CoordinateSpace.NORMALIZED_1000,
    provider: str = "glm",
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    frame = Frame(screen, space, grid, resize)
    text = (text or "").rsplit("</think>", 1)[-1]

    wrapped = _TOKENS.search(text)
    labelled = _ACTION.findall(text)
    if wrapped:
        source = wrapped.group(1)
    elif labelled:
        source = labelled[-1]
    else:
        loose = _CALL.search(text)
        if not loose:
            return []
        source = loose.group(0)
    source = source.strip()
    if not source:
        return []

    if source in _WORDS:
        name, args = _WORDS[source]
        return [action_from_call(name, dict(args), frame, provider)]

    if source.startswith("{"):
        try:
            args = json.loads(source)
        except json.JSONDecodeError as exc:
            # The documentation's own history example is a single-quoted dict.
            try:
                args = ast.literal_eval(source)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return [unknown(provider, "<unparseable>", str(exc), raw_action=source[:500])]
        return [action_from_call("", args, frame, provider)]

    try:
        name, positional, keyword = parse_call(source)
    except CallError as exc:
        return [unknown(provider, "<unparseable>", str(exc), raw_action=source[:500])]
    extra = {"positional_arguments": positional} if positional else {}
    return [action_from_call(name, keyword, frame, provider, metadata=extra)]
