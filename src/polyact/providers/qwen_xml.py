"""Tool calls emitted as text.

Open-weight checkpoints frequently do not get structured tool calling. They
emit the call inside the assistant's content, in the Hermes format the Qwen
chat template defines::

    <tool_call>
    {"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [412, 233]}}
    </tool_call>

Two things make this worth its own parser rather than a regex at the call site.

The model sometimes emits several blocks in one turn, and sometimes emits a
block whose JSON is truncated because it hit the output limit mid-object. A
truncated block is a *model* failure and belongs in the trace as one. A parser
that throws on it turns it into an exception the harness reports as
infrastructure, which then pollutes the model's score.

The second is that the tag is shared by formats that are not JSON at all.
Qwen-CUA writes ``<function=computer_use><parameter=action>`` inside the same
``<tool_call>``, and that is read here too.
"""

from __future__ import annotations

import json
import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import quiet_literal

# The closing tag is optional, and that is the entire point of this parser.
#
# A model that hit its output limit mid-object emits `<tool_call>{"name": ...`
# and stops. A pattern requiring `</tool_call>` matches nothing, `findall`
# returns an empty list, and the turn reads as narration — so after a few of
# them the harness reports "no tool calls", which is the wrong diagnosis for a
# model that was making one when it ran out of room. Matching to end-of-string
# lets the JSON decoder fail, which is where the failure is recorded as the
# model failure it is.
_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|\Z)", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)


def parse_xml_tool_calls(
    text: str,
    screen: Screen,
    space: CoordinateSpace = CoordinateSpace.NORMALIZED_1000,
    provider: str = "openrouter",
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    frame = Frame(screen, space, grid, resize)
    actions: list[NormalizedAction] = []
    for index, block in enumerate(_BLOCK.findall(text or "")):
        bookkeeping = {"block_index": index}

        if block.lstrip().startswith("<function="):
            found = _FUNCTION.findall(block)
            if not found:
                actions.append(unknown(provider, "<unparseable>", "no <function=...> block",
                                       raw_block=block[:500], **bookkeeping))
            for name, body in found:
                args = {key: _scalar(value) for key, value in _PARAMETER.findall(body)}
                actions.append(action_from_call(name, args, frame, provider,
                                                metadata=dict(bookkeeping)))
            continue

        try:
            call = json.loads(block)
        except (json.JSONDecodeError, RecursionError) as exc:
            # Fara's reference parser falls back to a Python literal, because
            # the model sometimes writes the object with single quotes.
            try:
                call = quiet_literal(block)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                actions.append(unknown(provider, "<unparseable>", str(exc),
                                       raw_block=block[:500], **bookkeeping))
                continue

        if not isinstance(call, dict):
            actions.append(unknown(provider, "<unparseable>", "tool call is not an object",
                                   raw_block=block[:500], **bookkeeping))
            continue

        name = call.get("name", "")
        args = call.get("arguments") or call.get("args") or call.get("parameters") or {}
        if isinstance(args, str):  # some templates double-encode the arguments
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, RecursionError):
                pass
        actions.append(
            action_from_call(name if isinstance(name, str) else "", args, frame, provider,
                             metadata=bookkeeping)
        )
    return actions


def _scalar(value: str):
    """A ``<parameter>`` body: JSON if it is JSON, otherwise the text itself."""
    value = value.strip()
    try:
        return json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        return value
