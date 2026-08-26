"""Tool calls emitted as text.

Small open-weight checkpoints served through vLLM or OpenRouter frequently do
not get structured tool calling. They emit the call inside the assistant's
content::

    <tool_call>{"name": "click_at", "arguments": {"x": 412, "y": 233}}</tool_call>

Two things make this worth its own parser rather than a regex at the call site.

The model sometimes emits several blocks in one turn, and sometimes emits a
block whose JSON is truncated because it hit the output limit mid-object. A
truncated block is a *model* failure and belongs in the trace as one. A parser
that throws on it turns it into an exception the harness reports as
infrastructure, which then pollutes the model's score.
"""

from __future__ import annotations

import json
import re

from ..coordinates import CoordinateSpace, FixedGrid, Screen, as_number, as_point, to_pixels
from ..schema import ActionType, NormalizedAction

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

_TYPES = {
    "click": ActionType.CLICK,
    "click_at": ActionType.CLICK,
    "left_click": ActionType.CLICK,
    "double_click": ActionType.DOUBLE_CLICK,
    "right_click": ActionType.RIGHT_CLICK,
    "type": ActionType.TYPE,
    "type_text": ActionType.TYPE,
    "key": ActionType.KEY,
    "hotkey": ActionType.KEY,
    "scroll": ActionType.SCROLL,
    "drag": ActionType.DRAG,
    "wait": ActionType.WAIT,
    "terminate": ActionType.FINISH,
    "finished": ActionType.FINISH,
}


def parse_xml_tool_calls(
    text: str,
    screen: Screen,
    space: CoordinateSpace = CoordinateSpace.NORMALIZED_1000,
    provider: str = "openrouter",
    grid: FixedGrid | None = None,
) -> list[NormalizedAction]:
    actions: list[NormalizedAction] = []
    for index, block in enumerate(_BLOCK.findall(text or "")):
        try:
            call = json.loads(block)
        except json.JSONDecodeError as exc:
            actions.append(
                NormalizedAction(
                    type=ActionType.UNKNOWN,
                    provider=provider,
                    raw_name="<unparseable>",
                    metadata={
                        "parse_error": str(exc),
                        "raw_block": block[:500],
                        "block_index": index,
                    },
                )
            )
            continue

        name = call.get("name", "")
        args = call.get("arguments") or call.get("args") or {}
        kind = _TYPES.get(name, ActionType.UNKNOWN)

        raw_point = _xy(args)
        point = to_pixels(raw_point, space, screen, grid) if raw_point else None

        keys = args.get("keys") or args.get("key")
        if isinstance(keys, str):
            keys = keys.split("+")

        actions.append(
            NormalizedAction(
                type=kind,
                provider=provider,
                raw_name=name,
                point=point,
                raw_point=raw_point,
                space=space,
                text=args.get("text") or args.get("content"),
                keys=tuple(keys or ()),
                # Everything provider-specific goes in metadata — the rule the
                # schema states and the other three parsers follow. This one
                # kept only its own bookkeeping, so `button`, `url`, `duration`
                # and anything else a checkpoint sent were silently dropped.
                metadata={
                    "block_index": index,
                    **{k: v for k, v in args.items() if k not in _CONSUMED},
                },
            )
        )
    return actions


# Argument names this parser has already turned into a typed field. Everything
# else survives into metadata.
_CONSUMED = frozenset(
    {
        "x",
        "y",
        "coordinate",
        "coordinates",
        "point",
        "start_coordinate",
        "text",
        "content",
        "keys",
        "key",
    }
)


def _xy(args: dict) -> tuple[float, float] | None:
    """Both coordinates, or neither. Never one of them and a TypeError.

    Accepts every spelling these checkpoints use for a point, including the
    wrong ones. `as_point` takes a coordinate field carrying two numbers
    however they are punctuated, because a checkpoint answering
    `{"x": "412, 233"}` meant the point and everybody can see it. Ambiguity is
    still refused there rather than guessed at.
    """
    named = as_point(args.get("x")) if isinstance(args.get("x"), str) else None
    if named:
        return named

    x, y = as_number(args.get("x")), as_number(args.get("y"))
    if x is not None and y is not None:
        return x, y

    for key in ("coordinate", "coordinates", "point", "start_coordinate"):
        pair = as_point(args.get(key))
        if pair:
            return pair

    # `x` alone, with no `y` anywhere, is not a point. Returning it as half a
    # pair used to reach `to_pixels`, which divided `None` and raised a
    # TypeError out of the parser — a model's malformed call logged as
    # infrastructure, which is the one thing this library exists to prevent.
    # The same rule is written out in `gemini._pair`.
    return None
