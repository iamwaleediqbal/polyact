"""Anthropic Messages API computer tool output.

Two shapes. The current ``computer_toolset_20260801`` names the action on the
block and batches several blocks into one turn::

    {"content": [{"type": "tool_use", "id": "toolu_01", "name": "left_click",
                  "toolset_name": "computer", "input": {"coordinate": [640, 60]}}]}

The earlier single-tool versions name the tool ``computer`` and put the action
inside the input::

    {"content": [{"type": "tool_use", "id": "toolu_1", "name": "computer",
                  "input": {"action": "left_click", "coordinate": [412, 233]}}]}

Coordinates are pixels of the screenshot that was returned to the model,
delivered as a two-element array. ``id`` has to come back as ``tool_use_id`` on
the following turn; sending an id the API did not issue returns a 400, so it is
carried through.
"""

from __future__ import annotations

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import ActionType, NormalizedAction
from ._common import TYPES, action_from_call, as_dict, as_list, frame_for

# Actions whose `text` is something to type or press. On every other action
# `text` (or `key`, on the 2025 tool versions) is a modifier held during it.
_TEXT_ACTIONS = {"type", "key", "hold_key"}


def parse_anthropic(
    payload: dict,
    screen: Screen,
    image: Screen | None = None,
    space: CoordinateSpace = CoordinateSpace.PIXEL,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    """Actions from a Messages API payload.

    ``image`` is the size of the screenshot that was sent, when it was
    downscaled from ``screen`` — which the documentation asks for on any
    display above its image limits.
    """
    frame = frame_for(screen, space, grid, resize, image)
    actions: list[NormalizedAction] = []
    for block in as_list(as_dict(payload).get("content")):
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        name = block.get("name") if isinstance(block.get("name"), str) else ""
        data = block.get("input")
        data = dict(data) if isinstance(data, dict) else {}
        toolset = block.get("toolset_name")
        extra: dict = {}

        if toolset is not None and toolset != "computer":
            # Another toolset can reuse a member name — the browser toolset has
            # its own `screenshot` and `key` — and has its own coordinate frame.
            # Reading its numbers as screen pixels would be a guess.
            actions.append(
                NormalizedAction(
                    type=ActionType.UNKNOWN,
                    provider="anthropic",
                    raw_name=name,
                    call_id=block.get("id"),
                    metadata={"toolset_name": toolset, "input": data},
                )
            )
            continue

        action = name if toolset == "computer" else data.get("action", name)
        if isinstance(action, str) and action not in _TEXT_ACTIONS:
            for field in ("text", "key"):
                if field in data and TYPES.get(action) not in (None, ActionType.FINISH):
                    data["modifiers"] = data.pop(field)
                    break

        actions.append(
            action_from_call(
                name, data, frame, "anthropic", call_id=block.get("id"), metadata=extra
            )
        )
    return actions
