"""The normalised action schema.

Everything a provider returns collapses into :class:`NormalizedAction`. The
rule that keeps this honest: **only fields every provider can populate get a
named slot.** Anything provider-specific goes in ``metadata``.

That rule is not stylistic. A named field that only two of four providers fill
reads as universal to every consumer downstream, and the two that leave it
``None`` become silent special cases in code that has no idea a special case
exists. ``metadata`` is ugly on purpose so that reaching for it is a decision.

Two fields are provider-optional and say so here rather than pretending
otherwise: ``call_id``, which only the providers that issue one can fill —
Gemini and the XML checkpoints do not — and ``end_point``, which is meaningful
only for a drag. Both are typed ``| None`` and a consumer must treat them that
way; the rule above is what keeps that list at two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .coordinates import CoordinateSpace


class ActionType(str, Enum):
    """What the model asked for, in one vocabulary.

    ``UNKNOWN`` is not an error. It means the provider named an action this
    vocabulary has no word for — ``pause_and_memorize_fact``, a custom tool —
    or that the call could not be read at all. ``raw_name`` says which, and
    ``metadata`` carries everything the model sent.
    """

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    TRIPLE_CLICK = "triple_click"
    RIGHT_CLICK = "right_click"
    MIDDLE_CLICK = "middle_click"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    LONG_PRESS = "long_press"
    TYPE = "type"
    KEY = "key"
    KEY_DOWN = "key_down"
    KEY_UP = "key_up"
    SCROLL = "scroll"
    DRAG = "drag"
    MOVE = "move"
    WAIT = "wait"
    SCREENSHOT = "screenshot"
    ZOOM = "zoom"
    CURSOR_POSITION = "cursor_position"
    NAVIGATE = "navigate"
    BACK = "back"
    FORWARD = "forward"
    HOME = "home"
    OPEN_APP = "open_app"
    SEARCH = "search"
    ASK_USER = "ask_user"
    FINISH = "finish"
    UNKNOWN = "unknown"


class TerminationReason(str, Enum):
    COMPLETED = "completed"
    MAX_TURNS = "max_turns"
    MAX_TOKENS = "max_tokens"
    MAX_TURNS_AND_TOKENS = "max_turns_and_tokens"
    NO_TOOL_CALLS = "no_tool_calls"
    TRANSPORT_ERROR = "transport_error"
    # The environment refused, not the model. Kept distinct from
    # TRANSPORT_ERROR because they point at different things to go and fix: one
    # is the provider, the other is the browser or desktop being driven.
    ENVIRONMENT_ERROR = "environment_error"
    # The caller's own `step` raised something that was not a transport
    # failure: a bug in the prompt builder, a parser called with the wrong
    # arguments, a KeyError on a response field. The model was not at fault and
    # neither was the provider or the environment, so it gets its own reason.
    HARNESS_ERROR = "harness_error"


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, int):
        # Past this many bits an integer is over Python's 4300-digit limit and
        # cannot be printed in decimal at all.
        return value if value.bit_length() < 14_000 else hex(value)
    try:
        if isinstance(value, dict):
            return {
                k if isinstance(k, str) else str(_jsonable(k)): _jsonable(v)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [_jsonable(item) for item in value]
        return repr(value)
    except (RecursionError, ValueError):
        return f"<{type(value).__name__}>"


@dataclass
class NormalizedAction:
    """One action, in screen pixels, whoever produced it."""

    type: ActionType
    provider: str
    raw_name: str
    call_id: str | None = None
    point: tuple[int, int] | None = None
    end_point: tuple[int, int] | None = None
    raw_point: tuple[float, float] | None = None
    space: CoordinateSpace = CoordinateSpace.PIXEL
    text: str | None = None
    keys: tuple[str, ...] = ()
    scroll: tuple[int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The action as plain JSON types, so a trace can always be written.

        Metadata holds what the model wrote. A model that answers in Python can
        write a set, bytes or ``...``, which ``json.dumps`` refuses, or ``NaN``,
        which it writes as something that is not JSON. Those become their repr.
        """
        return {
            "type": self.type.value,
            "provider": self.provider,
            "raw_name": self.raw_name,
            "call_id": self.call_id,
            "point": list(self.point) if self.point else None,
            "end_point": list(self.end_point) if self.end_point else None,
            "raw_point": list(self.raw_point) if self.raw_point else None,
            "space": self.space.value,
            "text": self.text,
            "keys": list(self.keys),
            "scroll": list(self.scroll) if self.scroll else None,
            "metadata": _jsonable(self.metadata),
        }


@dataclass
class TurnResult:
    """One model call: what it said, what it wants to do, what it cost."""

    actions: list[NormalizedAction] = field(default_factory=list)
    text: str = ""
    usage: Any = None
    raw: dict[str, Any] = field(default_factory=dict)
    # Set by the caller's `step` when the model answered and asked for nothing
    # more. The hosted computer-use APIs have no "finished" action: the model
    # ends a task by replying in text with no tool call, which is also exactly
    # what narrating instead of acting looks like. Only the caller can tell the
    # two apart — it has the stop reason — so it says so here.
    done: bool = False

    @property
    def has_actions(self) -> bool:
        return bool(self.actions)


class TransportError(RuntimeError):
    """The request never reached a model, or the response was not parseable.

    Kept separate from every model-side failure on purpose. A run that died
    because a proxy returned 502 is not evidence about the model, and folding
    the two together quietly biases every score you compute afterwards.
    """
