"""polyact: one action schema for computer-use agents.

    from polyact import Screen, parse_anthropic

    actions = parse_anthropic(response, Screen(1920, 1080))
    actions[0].point  # (412, 233) in real screen pixels, whoever produced it
"""

from .coordinates import (
    FARA_GRID,
    CoordinateSpace,
    FixedGrid,
    Resize,
    Screen,
    as_number,
    as_point,
    from_pixels,
    smart_resize,
    to_pixels,
)
from .models import ModelSpec, UnknownModelError, known_models, lookup, parse_any
from .providers import (
    parse_anthropic,
    parse_chat_completions,
    parse_cogagent,
    parse_gemini,
    parse_glm,
    parse_json_actions,
    parse_openai_responses,
    parse_pyautogui,
    parse_ui_tars,
    parse_xml_tool_calls,
)
from .runner import AgentRunner, RunResult
from .schema import (
    ActionType,
    NormalizedAction,
    TerminationReason,
    TransportError,
    TurnResult,
)
from .usage import Pricing, Usage, extract_usage

__version__ = "0.1.0"


def __getattr__(name: str):
    """Import the HTTP client only when somebody asks for it.

    Everything else in this package is pure: parsers, coordinate conversion and
    token arithmetic, none of which touch the network. Importing the client at
    module level made ``httpx`` a hard requirement of ``import polyact``, so a
    harness that only wanted to normalise a response — which is the whole point
    of the library — could not import it without installing an HTTP stack it
    would never call.

    ``from polyact import OpenRouterClient`` still works, and names the extra
    when it cannot: a bare ``No module named 'httpx'`` tells a reader nothing
    about which package they are missing or how to get it.
    """
    if name in ("OpenRouterClient", "FREE_ONLY"):
        try:
            from . import client
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(
                f"polyact.{name} needs httpx: pip install 'polyact[http]'"
            ) from exc
        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# `OpenRouterClient` and `FREE_ONLY` are deliberately absent. They are real
# attributes, reachable by name, but listing them here would make
# `from polyact import *` resolve both through `__getattr__` and import httpx —
# undoing the whole point of the lazy import above.
__all__ = [
    "FARA_GRID",
    "ActionType",
    "AgentRunner",
    "CoordinateSpace",
    "FixedGrid",
    "ModelSpec",
    "NormalizedAction",
    "Pricing",
    "Resize",
    "RunResult",
    "Screen",
    "TerminationReason",
    "TransportError",
    "TurnResult",
    "UnknownModelError",
    "Usage",
    "__version__",
    "as_number",
    "as_point",
    "extract_usage",
    "from_pixels",
    "known_models",
    "lookup",
    "parse_anthropic",
    "parse_any",
    "parse_chat_completions",
    "parse_cogagent",
    "parse_gemini",
    "parse_glm",
    "parse_json_actions",
    "parse_openai_responses",
    "parse_pyautogui",
    "parse_ui_tars",
    "parse_xml_tool_calls",
    "smart_resize",
    "to_pixels",
]
