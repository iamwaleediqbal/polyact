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

import json
import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import CallError, parse_call, quiet_literal

_BOX_OPEN, _BOX_CLOSE = "<|begin_of_box|>", "<|end_of_box|>"
# Two small patterns instead of one lazy match with a lookahead, which rescanned
# the whitespace after every newline and took a second on 40 kB of blank lines.
_ACTION = re.compile(r"Action[ \t]*:")
_NEXT_SECTION = re.compile(r"\n[ \t]*Memory[ \t]*:")
# `\b` so a long run of letters is tried once, not once from each letter.
_CALL = re.compile(r"\b\w+\([^)]*\)")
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

    # Two finds, not a lazy pattern: with the closing token missing, a pattern
    # rescans the rest of the text from every opening token.
    wrapped = None
    opened = text.find(_BOX_OPEN)
    if opened != -1:
        closed = text.find(_BOX_CLOSE, opened + len(_BOX_OPEN))
        if closed != -1:
            wrapped = text[opened + len(_BOX_OPEN) : closed]
    labels = list(_ACTION.finditer(text))
    if wrapped is not None:
        source = wrapped
    elif labels:
        source = text[labels[-1].end():]
        following = _NEXT_SECTION.search(source)
        if following:
            source = source[: following.start()]
    else:
        # Without a closing bracket nothing can match, and the search would
        # rescan the rest of the text from every opening one.
        loose = _CALL.search(text) if ")" in text else None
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
        except (ValueError, RecursionError) as exc:
            # The documentation's own history example is a single-quoted dict.
            try:
                args = quiet_literal(source)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return [unknown(provider, "<unparseable>", str(exc), raw_action=source[:500])]
        return [action_from_call("", args, frame, provider)]

    try:
        name, positional, keyword = parse_call(source)
    except CallError as exc:
        return [unknown(provider, "<unparseable>", str(exc), raw_action=source[:500])]
    extra = {"positional_arguments": positional} if positional else {}
    return [action_from_call(name, keyword, frame, provider, metadata=extra)]
