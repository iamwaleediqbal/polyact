"""CogAgent grounded operations.

The model answers in labelled lines, and the one that carries the action is::

    Grounded Operation: CLICK(box=[[219,186,311,207]], element_type='Clickable text', element_info='Mark all emails as read')

The position is always a box, in thousandths of the screen, and the operation
acts on its centre. The box is kept in ``metadata["raw_box"]``.

The documentation writes the numbers zero-padded, ``[[000,086,999,932]]``,
which is neither JSON nor a Python literal. They are read as plain numbers.
"""

from __future__ import annotations

import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import CallError, parse_call

_OPERATION = re.compile(r"Grounded Operation:\s*(.*)")
_BOX = re.compile(r"box=\[\[?\s*([\d\s,]+?)\s*\]?\]")
_SENSITIVE = {"<<敏感操作>>": True, "<<一般操作>>": False}


def parse_cogagent(
    text: str,
    screen: Screen,
    space: CoordinateSpace = CoordinateSpace.NORMALIZED_1000,
    provider: str = "cogagent",
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    frame = Frame(screen, space, grid, resize)
    text = text or ""
    found = _OPERATION.findall(text)
    if not found:
        return []
    source = found[-1].strip()

    extra: dict = {}
    for marker, sensitive in _SENSITIVE.items():
        if marker in text:
            extra["sensitive"] = sensitive
        source = source.replace(marker, "").strip()

    # Pull the box out before parsing: `000` is not a number Python will read.
    box = _BOX.search(source)
    if box:
        source = source[: box.start()] + "box=None" + source[box.end():]

    try:
        name, positional, keyword = parse_call(source)
    except CallError as exc:
        return [unknown(provider, "<unparseable>", str(exc), raw_action=found[-1][:500], **extra)]

    if box:
        keyword["box"] = [int(n) for n in re.findall(r"\d+", box.group(1))]
    if positional:
        extra["positional_arguments"] = positional
    return [action_from_call(name, keyword, frame, provider, metadata=extra)]
