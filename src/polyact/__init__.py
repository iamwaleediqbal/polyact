"""polyact: one action schema for computer-use agents.

    from polyact import Screen, parse_anthropic

    actions = parse_anthropic(response, Screen(1920, 1080))
    actions[0].point  # (412, 233) in real screen pixels, whoever produced it
"""

from .coordinates import (
    FARA_GRID,
    CoordinateSpace,
    FixedGrid,
    Screen,
    from_pixels,
    to_pixels,
)
from .providers import (
    parse_anthropic,
    parse_gemini,
    parse_openai_responses,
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
from .usage import FREE, Pricing, Usage, extract_usage

__version__ = "0.1.0"


def __getattr__(name: str):
    """Import the HTTP client only when somebody asks for it.

    Everything else in this package is pure: parsers, coordinate conversion and
    token arithmetic, none of which touch the network. Importing the client at
    module level made ``httpx`` a hard requirement of ``import polyact``, so a
    harness that only wanted to normalise a response — which is the whole point
    of the library — could not import it without installing an HTTP stack it
    would never call.

    ``from polyact import OpenRouterClient`` still works and still raises a
    clear ImportError if the extra is missing.
    """
    if name == "OpenRouterClient":
        from .client import OpenRouterClient

        return OpenRouterClient
    if name == "FREE_ONLY":
        from .client import FREE_ONLY

        return FREE_ONLY
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "FARA_GRID",
    "FREE",
    "FREE_ONLY",
    "ActionType",
    "AgentRunner",
    "CoordinateSpace",
    "FixedGrid",
    "NormalizedAction",
    "OpenRouterClient",
    "Pricing",
    "RunResult",
    "Screen",
    "TerminationReason",
    "TransportError",
    "TurnResult",
    "Usage",
    "__version__",
    "extract_usage",
    "from_pixels",
    "parse_anthropic",
    "parse_gemini",
    "parse_openai_responses",
    "parse_xml_tool_calls",
    "to_pixels",
]
