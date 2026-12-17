"""What every parser shares: one function call in, one action out.

Providers disagree about the envelope — a JSON item, a tagged block of text, a
line of Python — and about very little inside it. Once the envelope is off,
almost all of them are holding a name and a dictionary of arguments, and the
arguments are spelled from a small common vocabulary: ``coordinate``,
``start_box``, ``keys``, ``text``, ``direction``.

So the envelopes get a module each and this is where they meet. A spelling
taught here is understood by every parser at once, which is the point: a
checkpoint that borrows another family's argument names — they do, they were
trained on each other's data — is read correctly instead of dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..coordinates import (
    CoordinateSpace,
    FixedGrid,
    Resize,
    Screen,
    as_number,
    to_pixels,
)
from ..schema import ActionType, NormalizedAction

Point = tuple[float, float]
Box = tuple[float, float, float, float]

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

# Lower-case name -> type. Names are the ones the providers document; the
# source for each family is in docs/MODEL_CONVENTIONS.md.
TYPES: dict[str, ActionType] = {
    # pointer
    "click": ActionType.CLICK,
    "left_click": ActionType.CLICK,
    "left_single": ActionType.CLICK,
    "click_at": ActionType.CLICK,
    "click_absolute": ActionType.CLICK,
    "click_element": ActionType.CLICK,
    "tap": ActionType.CLICK,
    "double_click": ActionType.DOUBLE_CLICK,
    "left_double": ActionType.DOUBLE_CLICK,
    "left_double_click": ActionType.DOUBLE_CLICK,
    "doubleclick": ActionType.DOUBLE_CLICK,
    "triple_click": ActionType.TRIPLE_CLICK,
    "tripleclick": ActionType.TRIPLE_CLICK,
    "right_click": ActionType.RIGHT_CLICK,
    "right_single": ActionType.RIGHT_CLICK,
    "rightclick": ActionType.RIGHT_CLICK,
    "middle_click": ActionType.MIDDLE_CLICK,
    "middleclick": ActionType.MIDDLE_CLICK,
    "left_mouse_down": ActionType.MOUSE_DOWN,
    "mouse_down": ActionType.MOUSE_DOWN,
    "mousedown": ActionType.MOUSE_DOWN,
    "left_mouse_up": ActionType.MOUSE_UP,
    "mouse_up": ActionType.MOUSE_UP,
    "mouseup": ActionType.MOUSE_UP,
    "long_press": ActionType.LONG_PRESS,
    "mouse_move": ActionType.MOVE,
    "move": ActionType.MOVE,
    "move_to": ActionType.MOVE,
    "moveto": ActionType.MOVE,
    "hover": ActionType.MOVE,
    "hover_at": ActionType.MOVE,
    "left_click_drag": ActionType.DRAG,
    "left_drag": ActionType.DRAG,
    "drag": ActionType.DRAG,
    "dragto": ActionType.DRAG,
    "drag_and_drop": ActionType.DRAG,
    "swipe": ActionType.DRAG,
    "select": ActionType.DRAG,
    "scroll": ActionType.SCROLL,
    "hscroll": ActionType.SCROLL,
    "scroll_at": ActionType.SCROLL,
    "scroll_document": ActionType.SCROLL,
    "scroll_up": ActionType.SCROLL,
    "scroll_down": ActionType.SCROLL,
    "scroll_left": ActionType.SCROLL,
    "scroll_right": ActionType.SCROLL,
    # keyboard
    "type": ActionType.TYPE,
    "type_text": ActionType.TYPE,
    "type_text_at": ActionType.TYPE,
    "input_text": ActionType.TYPE,
    "write_element_abs": ActionType.TYPE,
    "write": ActionType.TYPE,
    "typewrite": ActionType.TYPE,
    "key": ActionType.KEY,
    "keypress": ActionType.KEY,
    "key_press": ActionType.KEY,
    "press_key": ActionType.KEY,
    "hotkey": ActionType.KEY,
    "key_combination": ActionType.KEY,
    "keyboard_enter": ActionType.KEY,
    "hold_key": ActionType.KEY,
    "key_down": ActionType.KEY_DOWN,
    "keydown": ActionType.KEY_DOWN,
    "key_up": ActionType.KEY_UP,
    "keyup": ActionType.KEY_UP,
    # everything else
    "wait": ActionType.WAIT,
    "wait_5_seconds": ActionType.WAIT,
    "sleep": ActionType.WAIT,
    "screenshot": ActionType.SCREENSHOT,
    "take_screenshot": ActionType.SCREENSHOT,
    "zoom": ActionType.ZOOM,
    "cursor_position": ActionType.CURSOR_POSITION,
    "navigate": ActionType.NAVIGATE,
    "visit_url": ActionType.NAVIGATE,
    "goto": ActionType.NAVIGATE,
    "open_web_browser": ActionType.NAVIGATE,
    "go_back": ActionType.BACK,
    "history_back": ActionType.BACK,
    "navigate_back": ActionType.BACK,
    "press_back": ActionType.BACK,
    "go_forward": ActionType.FORWARD,
    "press_home": ActionType.HOME,
    "navigate_home": ActionType.HOME,
    "open_app": ActionType.OPEN_APP,
    "open": ActionType.OPEN_APP,
    "launch": ActionType.OPEN_APP,
    "search": ActionType.SEARCH,
    "web_search": ActionType.SEARCH,
    "call_user": ActionType.ASK_USER,
    "ask_user": ActionType.ASK_USER,
    "ask_user_question": ActionType.ASK_USER,
    "interact": ActionType.ASK_USER,
    "terminate": ActionType.FINISH,
    "finished": ActionType.FINISH,
    "answer": ActionType.FINISH,
    "status": ActionType.FINISH,
    "stop": ActionType.FINISH,
    "done": ActionType.FINISH,
    "fail": ActionType.FINISH,
    "end": ActionType.FINISH,
}

_KEYBOARD = (ActionType.KEY, ActionType.KEY_DOWN, ActionType.KEY_UP)
_DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

# Argument names, in the order they are tried.
_START = ("start_coordinate", "start_box", "start_point", "startCoordinate")
_MAIN = (
    "coordinate", "coordinates", "point", "position", "box", "box_2d", "bbox_2d", "bbox", "region",
)
_END = ("coordinate2", "end_coordinate", "end_box", "end_point", "endCoordinate")
_START_XY = (("start_x", "start_y"),)
_END_XY = (("destination_x", "destination_y"), ("end_x", "end_y"))
_TEXT = ("text", "content", "text_value", "answer", "question")
_AMOUNT = ("scroll_amount", "amount", "step_count", "step", "clicks")


@dataclass(frozen=True)
class Frame:
    """How to read a coordinate: the screen, and the space the model answers in."""

    screen: Screen
    space: CoordinateSpace = CoordinateSpace.PIXEL
    grid: FixedGrid | None = None
    resize: Resize | None = None

    def pixels(self, point: Point | None) -> tuple[int, int] | None:
        if point is None:
            return None
        return to_pixels(point, self.space, self.screen, self.grid, self.resize)


def frame_for(
    screen: Screen,
    space: CoordinateSpace,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
    image: Screen | None = None,
) -> Frame:
    """The frame for a pixel-space provider, allowing for a downscaled screenshot.

    OpenAI and Anthropic answer in the pixels of the screenshot they were sent,
    and both tell you to send a smaller one than the display. ``image`` is the
    size that was actually sent. Leave it out and the answer is read as screen
    pixels, which is right only when the two are the same size.
    """
    if image is not None and image != screen and space == CoordinateSpace.PIXEL:
        return Frame(screen, CoordinateSpace.FIXED_GRID, FixedGrid(image.width, image.height, 1))
    return Frame(screen, space, grid, resize)


def as_list(value: object) -> list:
    """The value if it is a list, and an empty list for anything else.

    A response body is whatever the server sent. ``"output": 1`` is not a list
    of items, and iterating it raises; so does ``.get`` on an item that is a
    number. Every envelope reader goes through this and :func:`as_dict`, so a
    malformed body yields no actions instead of an exception.
    """
    return value if isinstance(value, list) else []


def as_dict(value: object) -> dict:
    """The value if it is an object, and an empty one for anything else."""
    return value if isinstance(value, dict) else {}


def numbers(value: object) -> list[float]:
    """Every number in a coordinate field, however it was punctuated.

    ``[412, 233]``, ``[[219,186,311,207]]``, ``"(177,549)"``,
    ``"<point>200 300</point>"`` and CogAgent's zero-padded ``000,086`` all come
    back as plain floats. Anything that is not numbers comes back empty.
    """
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        number = as_number(value)
        return [] if number is None else [number]
    if isinstance(value, str):
        found = [as_number(n) for n in _NUMBER.findall(value)]
        # One number that is not finite spoils the field: dropping it would
        # turn a four-number box into three numbers, or a pair into a scalar.
        return [] if None in found else found  # type: ignore[return-value]
    if isinstance(value, (list, tuple)):
        found: list[float] = []
        for item in value:
            if isinstance(item, (list, tuple)):
                found.extend(numbers(item))
            else:
                number = as_number(item)
                if number is None:
                    return []
                found.append(number)
        return found
    return []


def read_point(value: object) -> tuple[Point | None, Box | None]:
    """A point, and the box it came from if the model answered with a box.

    Two numbers are a point. Four are a box ``x1, y1, x2, y2`` and the point is
    its centre, which is what every reference implementation that receives a
    box clicks. Any other count is not a position and is refused rather than
    guessed at.
    """
    found = numbers(value)
    if len(found) == 2:
        return (found[0], found[1]), None
    if len(found) == 4:
        x1, y1, x2, y2 = found
        return ((x1 + x2) / 2, (y1 + y2) / 2), (x1, y1, x2, y2)
    return None, None


def named_pair(args: dict, first: str, second: str) -> Point | None:
    """Both halves of a named pair, or neither."""
    a, b = as_number(args.get(first)), as_number(args.get(second))
    return (a, b) if a is not None and b is not None else None


def split_keys(value: object, separator: str = "+") -> tuple[str, ...]:
    """A key chord as a tuple, from a list or a joined string."""
    if isinstance(value, (list, tuple)):
        return tuple(str(k) for k in value)
    if isinstance(value, str) and value:
        if value == separator:  # the plus key itself
            return (value,)
        return tuple(part.strip() for part in value.split(separator) if part.strip())
    return ()


def direction_scroll(direction: object, amount: object) -> tuple[tuple[int, int], str] | None:
    """A scroll vector from a direction and an optional amount.

    Positive y is down and positive x is right, in every parser. The second
    value is the unit: ``"clicks"`` when the model gave an amount, and
    ``"direction"`` when it gave only a direction, in which case the vector is
    one unit long and the distance is the caller's to choose.
    """
    vector = _DIRECTIONS.get(str(direction).lower()) if direction is not None else None
    if vector is None:
        return None
    count = as_number(amount)
    if count is None:
        return vector, "direction"
    return (vector[0] * int(count), vector[1] * int(count)), "clicks"


def unknown(provider: str, raw_name: str, error: str, **metadata: Any) -> NormalizedAction:
    """A call that could not be read, kept as data about the model."""
    return NormalizedAction(
        type=ActionType.UNKNOWN,
        provider=provider,
        raw_name=raw_name,
        metadata={"parse_error": error, **metadata},
    )


def action_from_call(
    name: str,
    args: object,
    frame: Frame,
    provider: str,
    *,
    call_id: str | None = None,
    types: dict[str, ActionType] | None = None,
    key_separator: str = "+",
    metadata: dict[str, Any] | None = None,
) -> NormalizedAction:
    """Turn one named call with arguments into a :class:`NormalizedAction`.

    ``types`` overrides the shared name table for a family that uses a common
    word differently. ``metadata`` is merged in last, for the envelope's own
    bookkeeping.
    """
    extra = dict(metadata or {})
    if not isinstance(args, dict):
        return unknown(provider, name or "<unnamed>", "arguments are not an object",
                       arguments=args, **extra)
    args = dict(args)
    consumed: set[str] = set()

    # Qwen-style tools put the real action one level down:
    # {"name": "computer_use", "arguments": {"action": "left_click", ...}}.
    # Left unread, every call from those families is named "computer_use" and
    # nothing is recognised.
    for nested in ("action", "action_type"):
        inner = args.get(nested)
        if isinstance(inner, str) and inner:
            if name:
                extra.setdefault("tool", name)
            name = inner
            consumed.add(nested)
            break

    lookup = name.lower().strip() if isinstance(name, str) else ""
    kind = (types or {}).get(lookup) or TYPES.get(lookup, ActionType.UNKNOWN)

    # Qwen's mobile tool presses hardware buttons through one action.
    if lookup == "system_button":
        button = str(args.get("button", "")).lower()
        kind = {"back": ActionType.BACK, "home": ActionType.HOME}.get(button, ActionType.KEY)
        if kind is ActionType.KEY and button:
            args.setdefault("keys", [button])
        consumed.add("button")
        extra["button"] = args.get("button")

    def take(names: tuple[str, ...]) -> tuple[Point | None, Box | None]:
        for key in names:
            if key in args:
                point, box = read_point(args[key])
                if point is not None:
                    consumed.add(key)
                    return point, box
        return None, None

    def take_xy(pairs: tuple[tuple[str, str], ...]) -> Point | None:
        for first, second in pairs:
            pair = named_pair(args, first, second)
            if pair is not None:
                consumed.update((first, second))
                return pair
        return None

    start, start_box = take(_START)
    if start is None:
        start = take_xy(_START_XY)
    main, main_box = take(_MAIN)
    if main is None:
        # `x` carrying the whole pair, then named x and y.
        if isinstance(args.get("x"), (str, list, tuple)):
            main, main_box = read_point(args["x"])
            if main is not None:
                consumed.add("x")
        if main is None:
            main = take_xy((("x", "y"),))
    end, end_box = take(_END)
    if end is None:
        end = take_xy(_END_XY)

    # Anthropic's drag names the origin `start_coordinate` and the destination
    # `coordinate`. Everybody else puts the origin in the main field.
    if start is not None and main is not None and end is None:
        raw_point, raw_box, end, end_box = start, start_box, main, main_box
    else:
        raw_point, raw_box = (main, main_box) if main is not None else (start, start_box)

    if raw_box is not None:
        extra["raw_box"] = list(raw_box)
    if end_box is not None:
        extra["raw_end_box"] = list(end_box)
    if end is not None:
        extra["raw_end_point"] = list(end)

    keys: tuple[str, ...] = ()
    if kind in _KEYBOARD:
        for key in ("keys", "key", "text"):
            if args.get(key):
                keys = split_keys(args[key], key_separator)
                consumed.add(key)
                break
        if lookup == "keyboard_enter" and not keys:
            keys = ("enter",)

    text = None
    if kind in (ActionType.TYPE, ActionType.FINISH, ActionType.ASK_USER):
        for key in _TEXT:
            if isinstance(args.get(key), str):
                text = args[key]
                consumed.add(key)
                break

    scroll = None
    if kind is ActionType.SCROLL:
        scroll = _scroll(lookup, args, consumed, extra)

    if kind is ActionType.FINISH and lookup == "fail":
        extra.setdefault("status", "failure")

    extra.update({k: v for k, v in args.items() if k not in consumed})
    return NormalizedAction(
        type=kind,
        provider=provider,
        raw_name=name if isinstance(name, str) else "",
        call_id=call_id,
        point=frame.pixels(raw_point),
        end_point=frame.pixels(end),
        raw_point=raw_point,
        space=frame.space,
        text=text,
        keys=keys,
        scroll=scroll,
        metadata=extra,
    )


def _scroll(
    lookup: str, args: dict, consumed: set[str], extra: dict[str, Any]
) -> tuple[int, int] | None:
    # Qwen-family `scroll`: a signed amount, positive meaning up.
    if lookup == "scroll" and as_number(args.get("pixels")) is not None:
        consumed.add("pixels")
        extra["scroll_unit"] = "pixels"
        return (0, -int(as_number(args["pixels"])))

    # OpenAI: a signed distance on each axis.
    if "scroll_x" in args or "scroll_y" in args:
        consumed.update(("scroll_x", "scroll_y"))
        extra["scroll_unit"] = "pixels"
        return (int(as_number(args.get("scroll_x")) or 0), int(as_number(args.get("scroll_y")) or 0))

    direction = None
    for key in ("direction", "scroll_direction"):
        if key in args:
            direction = args[key]
            consumed.add(key)
            break
    if direction is None and lookup.startswith("scroll_"):
        direction = lookup.removeprefix("scroll_")  # CogAgent: SCROLL_DOWN

    amount = None
    for key in _AMOUNT:
        if key in args:
            amount = args[key]
            consumed.add(key)
            break

    found = direction_scroll(direction, amount)
    if found is None:
        # `hscroll` lands here: its sign convention is not documented anywhere
        # this library could cite, so the amount stays in metadata unread.
        return None
    extra["scroll_unit"] = found[1]
    return found[0]
