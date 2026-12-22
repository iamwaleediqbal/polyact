"""pyautogui code as model output.

OpenCUA, Aguvis and several OSWorld baselines answer with Python::

    ```python
    pyautogui.click(x=1443, y=343)
    ```

The reference harnesses execute that string in a subprocess. This module never
does. It reads the code with :mod:`ast` and reports the calls it finds; nothing
the model wrote is evaluated, imported or run. A statement that is not a
literal call — a loop, a variable, an ``os.system`` — comes back as an
``UNKNOWN`` action that says why, so it is visible in the trace instead of
being either executed or silently dropped.

The numbers are whatever the checkpoint was trained on: pixels of the
smart-resized image for OpenCUA, a 0-1 fraction for Aguvis. ``space`` says
which, and :func:`polyact.parse_any` supplies it from the model id.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen, as_number
from ..schema import ActionType, NormalizedAction
from ._common import Frame, action_from_call, unknown
from ._pycall import dotted_name, literal, quiet_parse

# Positional parameter order, from pyautogui 0.9.54's own signatures.
_POSITIONAL: dict[str, tuple[str, ...]] = {
    "pyautogui.click": ("x", "y", "clicks", "interval", "button", "duration"),
    "pyautogui.leftClick": ("x", "y", "interval", "duration"),
    "pyautogui.rightClick": ("x", "y", "interval", "duration"),
    "pyautogui.middleClick": ("x", "y", "interval", "duration"),
    "pyautogui.doubleClick": ("x", "y", "interval", "button", "duration"),
    "pyautogui.tripleClick": ("x", "y", "interval", "button", "duration"),
    "pyautogui.mouseDown": ("x", "y", "button", "duration"),
    "pyautogui.mouseUp": ("x", "y", "button", "duration"),
    "pyautogui.moveTo": ("x", "y", "duration"),
    "pyautogui.dragTo": ("x", "y", "duration", "tween", "button"),
    "pyautogui.moveRel": ("xOffset", "yOffset", "duration"),
    "pyautogui.move": ("xOffset", "yOffset", "duration"),
    "pyautogui.dragRel": ("xOffset", "yOffset", "duration", "tween", "button"),
    "pyautogui.drag": ("xOffset", "yOffset", "duration", "tween", "button"),
    "pyautogui.scroll": ("clicks", "x", "y"),
    "pyautogui.vscroll": ("clicks", "x", "y"),
    "pyautogui.hscroll": ("clicks", "x", "y"),
    "pyautogui.write": ("message", "interval"),
    "pyautogui.typewrite": ("message", "interval"),
    "pyautogui.press": ("keys", "presses", "interval"),
    "pyautogui.keyDown": ("key",),
    "pyautogui.keyUp": ("key",),
    "pyautogui.sleep": ("seconds",),
    "time.sleep": ("seconds",),
    # The plugin calls OpenCUA and Aguvis emit beside pyautogui.
    "computer.triple_click": ("x", "y"),
    "computer.wait": ("seconds",),
    "computer.terminate": ("status", "answer"),
    "mobile.long_press": ("x", "y"),
    "mobile.swipe": ("from_coord", "to_coord"),
    "mobile.wait": ("seconds",),
    "mobile.open_app": ("app_name",),
    "mobile.terminate": ("status",),
    "browser.select_option": ("x", "y", "value"),
}

_NAMES: dict[str, tuple[str, ActionType]] = {
    "pyautogui.click": ("click", ActionType.CLICK),
    "pyautogui.leftClick": ("click", ActionType.CLICK),
    "pyautogui.rightClick": ("right_click", ActionType.RIGHT_CLICK),
    "pyautogui.middleClick": ("middle_click", ActionType.MIDDLE_CLICK),
    "pyautogui.doubleClick": ("double_click", ActionType.DOUBLE_CLICK),
    "pyautogui.tripleClick": ("triple_click", ActionType.TRIPLE_CLICK),
    "pyautogui.mouseDown": ("mouse_down", ActionType.MOUSE_DOWN),
    "pyautogui.mouseUp": ("mouse_up", ActionType.MOUSE_UP),
    "pyautogui.moveTo": ("move", ActionType.MOVE),
    "pyautogui.moveRel": ("move", ActionType.MOVE),
    "pyautogui.move": ("move", ActionType.MOVE),
    "pyautogui.dragTo": ("drag", ActionType.DRAG),
    "pyautogui.dragRel": ("drag", ActionType.DRAG),
    "pyautogui.drag": ("drag", ActionType.DRAG),
    "pyautogui.scroll": ("scroll", ActionType.SCROLL),
    "pyautogui.vscroll": ("scroll", ActionType.SCROLL),
    "pyautogui.hscroll": ("hscroll", ActionType.SCROLL),
    "pyautogui.write": ("type", ActionType.TYPE),
    "pyautogui.typewrite": ("type", ActionType.TYPE),
    "pyautogui.press": ("key", ActionType.KEY),
    "pyautogui.hotkey": ("key", ActionType.KEY),
    "pyautogui.shortcut": ("key", ActionType.KEY),
    "pyautogui.keyDown": ("key_down", ActionType.KEY_DOWN),
    "pyautogui.keyUp": ("key_up", ActionType.KEY_UP),
    "pyautogui.sleep": ("wait", ActionType.WAIT),
    "time.sleep": ("wait", ActionType.WAIT),
    "computer.triple_click": ("triple_click", ActionType.TRIPLE_CLICK),
    "computer.wait": ("wait", ActionType.WAIT),
    "computer.terminate": ("terminate", ActionType.FINISH),
    "mobile.terminate": ("terminate", ActionType.FINISH),
    "mobile.home": ("press_home", ActionType.HOME),
    "mobile.back": ("press_back", ActionType.BACK),
    "mobile.wait": ("wait", ActionType.WAIT),
    "mobile.long_press": ("long_press", ActionType.LONG_PRESS),
    "mobile.open_app": ("open_app", ActionType.OPEN_APP),
    "mobile.swipe": ("swipe", ActionType.DRAG),
}

_BUTTON_CLICK = {"right": ActionType.RIGHT_CLICK, "middle": ActionType.MIDDLE_CLICK}
_COUNT_CLICK = {2: ActionType.DOUBLE_CLICK, 3: ActionType.TRIPLE_CLICK}

# A word after the fence is a language tag only when a newline follows it.
# OSWorld's "```DONE```" is a fence around a command, not a language.
_FENCE = re.compile(r"```(?:\w+[ \t]*\n)?(.*?)```", re.DOTALL)
_OPEN_FENCE = re.compile(r"```(?:\w+[ \t]*\n)?")
_CODE_LINE = re.compile(r"^\s*(?:pyautogui|computer|mobile|browser|time)\.\w+\s*\(")
# OSWorld's bare commands, as a whole block or a block's last line.
_WORDS = {
    "WAIT": ("wait", {}),
    "DONE": ("terminate", {"status": "success"}),
    "FAIL": ("terminate", {"status": "failure"}),
}


def parse_pyautogui(
    code: str,
    screen: Screen,
    space: CoordinateSpace = CoordinateSpace.PIXEL,
    provider: str = "pyautogui",
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
) -> list[NormalizedAction]:
    """Actions from pyautogui code, fenced or bare, with prose around it or not."""
    frame = Frame(screen, space, grid, resize)
    actions: list[NormalizedAction] = []
    for block in _blocks(code or ""):
        actions.extend(_block(block, frame, provider))
    return actions


def _blocks(text: str) -> list[str]:
    fenced = [b.strip() for b in _FENCE.findall(text) if b.strip()]
    if fenced:
        return fenced
    if "```" in text:
        # An opening fence and no closing one: the response was cut off. The
        # code after it is still read, and its unfinished last line fails to
        # parse where the failure is recorded against the model.
        return [_OPEN_FENCE.split(text)[-1].strip()]
    # No fence. Keep the lines that are code and drop the prose around them;
    # Aguvis glues its thought and its call together with no delimiter at all.
    lines = [
        line for line in text.splitlines()
        if _CODE_LINE.match(line) or line.strip() in _WORDS
    ]
    return ["\n".join(lines)] if lines else []


def _block(block: str, frame: Frame, provider: str) -> list[NormalizedAction]:
    if block in _WORDS:
        name, args = _WORDS[block]
        return [action_from_call(name, dict(args), frame, provider, metadata={"raw_code": block})]

    try:
        tree = quiet_parse(block)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        # One bad line should not cost the lines around it. Statements are
        # retried one line at a time; a line that still fails is the model's
        # malformed call and is reported as that.
        actions: list[NormalizedAction] = []
        for line in block.splitlines():
            if not line.strip():
                continue
            if line.strip() in _WORDS:
                actions.extend(_block(line.strip(), frame, provider))
                continue
            try:
                tree = quiet_parse(line.strip())
            except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
                actions.append(unknown(provider, "<unparseable>", str(exc), raw_code=line[:500]))
                continue
            actions.extend(_statements(tree, line, frame, provider))
        return actions
    return _statements(tree, block, frame, provider)


def _segment(lines: list[bytes], node: ast.AST) -> str:
    """The source text of one statement, from lines that were split once.

    ``ast.get_source_segment`` splits the whole source on every call, which
    made a block of a few thousand calls take seconds. Offsets are in UTF-8
    bytes, which is why the lines are held as bytes.
    """
    first, last = node.lineno - 1, node.end_lineno - 1  # type: ignore[attr-defined]
    start, end = node.col_offset, node.end_col_offset  # type: ignore[attr-defined]
    if first == last:
        chunk = lines[first][start:end]
    else:
        chunk = b"".join([lines[first][start:], *lines[first + 1 : last], lines[last][:end]])
    return chunk.decode("utf-8", errors="replace")


def _statements(tree: ast.Module, source: str, frame: Frame, provider: str):
    actions: list[NormalizedAction] = []
    lines = source.encode("utf-8").splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        try:
            text = _segment(lines, node)
        except (AttributeError, IndexError, TypeError):
            text = ast.unparse(node)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Name):
            word = node.value.id
            if word in _WORDS:
                name, args = _WORDS[word]
                actions.append(action_from_call(name, dict(args), frame, provider,
                                                metadata={"raw_code": word}))
                continue
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            actions.append(unknown(provider, type(node).__name__,
                                   "statement is not a single call", raw_code=text[:500]))
            continue
        actions.append(_call(node.value, text, frame, provider))
    return actions


def _call(node: ast.Call, text: str, frame: Frame, provider: str) -> NormalizedAction:
    target = dotted_name(node.func)
    if target is None:
        return unknown(provider, "<call>", "call target is not a name", raw_code=text[:500])

    try:
        positional = [literal(arg) for arg in node.args]
        args: dict[str, Any] = {kw.arg: literal(kw.value) for kw in node.keywords if kw.arg}
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        # A variable or an expression: its value exists only at run time, and
        # this module does not run anything.
        return unknown(provider, target, "an argument is not a literal", raw_code=text[:500])

    if target in ("pyautogui.hotkey", "pyautogui.shortcut"):
        keys = positional[0] if len(positional) == 1 and isinstance(positional[0], (list, tuple)) \
            else positional
        args.pop("interval", None)
        # Models spell the keys as keywords often enough that OSWorld rewrites it.
        keys = list(keys) + [v for k, v in list(args.items()) if k.startswith("key")]
        args = {"keys": [str(k) for k in keys]}
    elif target in _POSITIONAL:
        for name, value in zip(_POSITIONAL[target], positional):
            args.setdefault(name, value)
        if len(positional) > len(_POSITIONAL[target]):
            args["extra_positional"] = positional[len(_POSITIONAL[target]):]
    elif positional:
        args["positional_arguments"] = positional

    if target not in _NAMES:
        # Not something this module knows: `browser.select_option`, `os.system`.
        # The arguments are kept; nothing is assumed about what it does.
        return action_from_call(target, args, frame, provider, metadata={"raw_code": text[:500]})

    name, kind = _NAMES[target]
    extra: dict[str, Any] = {"raw_code": text[:500]}

    # pyautogui accepts the pair as one argument: click((100, 200)).
    if isinstance(args.get("x"), (list, tuple)) and "y" not in args:
        args["coordinate"] = list(args.pop("x"))

    if target == "pyautogui.click":
        kind = _BUTTON_CLICK.get(str(args.get("button", "")).lower(), kind)
        if kind is ActionType.CLICK:
            count = as_number(args.get("clicks"))
            kind = _COUNT_CLICK.get(count, kind) if count is not None else kind

    if target in ("pyautogui.write", "pyautogui.typewrite") and "message" in args:
        args["text"] = args.pop("message")

    if target in ("pyautogui.dragTo", "mobile.swipe"):
        # `dragTo` names only where the drag ends; it starts wherever the
        # cursor already is, which this call does not say.
        if "x" in args and "y" in args:
            args["end_coordinate"] = [args.pop("x"), args.pop("y")]
        if "from_coord" in args:
            args["start_coordinate"] = args.pop("from_coord")
        if "to_coord" in args:
            args["end_coordinate"] = args.pop("to_coord")

    if target in ("pyautogui.moveRel", "pyautogui.move", "pyautogui.dragRel", "pyautogui.drag"):
        extra["relative"] = True  # offsets from the cursor, not a position

    if kind is ActionType.SCROLL and name == "scroll" and "clicks" in args:
        clicks = args.pop("clicks")
        if as_number(clicks) is not None:
            # Positive is up in pyautogui; positive y is down here.
            args["scroll_y"] = -int(clicks)
            extra["scroll_unit_override"] = "clicks"
        else:
            args["clicks_raw"] = clicks

    if kind is ActionType.FINISH and isinstance(args.get("answer"), str):
        args["text"] = args.pop("answer")

    action = action_from_call(name, args, frame, provider, types={name: kind}, metadata=extra)
    if action.metadata.pop("scroll_unit_override", None):
        action.metadata["scroll_unit"] = "clicks"
    return action
