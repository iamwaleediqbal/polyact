"""UI-TARS action strings.

The model answers with a thought and a line that looks like a function call::

    Thought: I need the Color Management option on the left.
    Action: click(start_box='(177,549)')

The position has been spelled four ways across versions and prompts, and all
four are read: ``'(x,y)'``, ``'<|box_start|>(x,y)<|box_end|>'``,
``'<point>x y</point>'`` and a four-number box, ``'[x1, y1, x2, y2]'`` or
``'<bbox>x1 y1 x2 y2</bbox>'``, whose centre is the point.

What the numbers mean depends on the checkpoint, and nothing in the text says
which. UI-TARS 1.0 answers on a 0-1000 grid. UI-TARS-1.5 answers in pixels of
the smart-resized image. So ``space`` is an argument, and
:func:`polyact.parse_any` supplies it from the model id.

The hosted Doubao-Seed models use a different envelope for the same actions,
``<seed:tool_call><function name="click">...``, which is read here as well.
"""

from __future__ import annotations

import re

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import ActionType, NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import CallError, parse_call

# UI-TARS uses two ordinary words differently from everyone else: `press` holds
# a key down until `release`, where pyautogui's `press` taps it.
_TYPES = {
    "press": ActionType.KEY_DOWN,
    "release": ActionType.KEY_UP,
    "navigate": ActionType.NAVIGATE,
}

_ACTION = re.compile(r"Action\s*[:：]")
_BOX_TOKENS = re.compile(r"<\|box_start\|>|<\|box_end\|>")
_SEED = re.compile(r"<seed:tool_call>(.*?)(?:</seed:tool_call>|\Z)", re.DOTALL)
_SEED_FUNCTION = re.compile(r'<function name="([^">]+)">(.*?)(?:</function>|\Z)', re.DOTALL)
_SEED_PARAMETER = re.compile(
    r'<parameter name="([^", ]+)" string="(?:true|false)">(.*?)</parameter>', re.DOTALL
)
_KEY_SPLIT = re.compile(r"[\s+]+")


def parse_ui_tars(
    text: str,
    screen: Screen,
    space: CoordinateSpace = CoordinateSpace.NORMALIZED_1000,
    provider: str = "ui_tars",
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    frame = Frame(screen, space, grid, resize)
    text = text or ""

    if "<seed:tool_call>" in text:
        return _seed(text, frame, provider)

    # Only what follows the last `Action:` is an action. Everything before it
    # is thought, and a thought is free to contain the word.
    found = list(_ACTION.finditer(text))
    if not found:
        return []
    body = _BOX_TOKENS.sub("", text[found[-1].end():]).strip().strip("`").strip()

    actions: list[NormalizedAction] = []
    # Several actions in one turn are separated by a blank line.
    for index, source in enumerate(part for part in re.split(r"\n\s*\n", body) if part.strip()):
        source = source.strip()
        try:
            name, positional, keyword = parse_call(source)
        except CallError as exc:
            actions.append(unknown(provider, "<unparseable>", str(exc),
                                   raw_action=source[:500], action_index=index))
            continue
        extra = {"action_index": index}
        if positional:
            extra["positional_arguments"] = positional
        actions.append(_action(name, keyword, frame, provider, extra))
    return actions


def _action(name: str, args: dict, frame: Frame, provider: str, extra: dict) -> NormalizedAction:
    args = dict(args)
    # hotkey(key='ctrl c'): keys are separated by a space, and sometimes a plus.
    if name in ("hotkey", "press", "release") and isinstance(args.get("key"), str):
        args["keys"] = [k for k in _KEY_SPLIT.split(args.pop("key").strip()) if k]
    return action_from_call(name, args, frame, provider, types=_TYPES, metadata=extra)


def _seed(text: str, frame: Frame, provider: str) -> list[NormalizedAction]:
    actions: list[NormalizedAction] = []
    for block_index, block in enumerate(_SEED.findall(text)):
        functions = _SEED_FUNCTION.findall(block)
        if not functions:
            actions.append(unknown(provider, "<unparseable>", "no <function> in tool call",
                                   raw_block=block[:500], block_index=block_index))
        for name, body in functions:
            args = {key: value.strip() for key, value in _SEED_PARAMETER.findall(body)}
            actions.append(_action(name, args, frame, provider, {"block_index": block_index}))
    return actions
