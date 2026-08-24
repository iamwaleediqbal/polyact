"""polyact: one action schema for computer-use agents.

    from polyact import Screen, parse_anthropic

    actions = parse_anthropic(response, Screen(1920, 1080))
    actions[0].point  # (412, 233) in real screen pixels, whoever produced it
"""

from .client import OpenRouterClient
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

__all__ = [
    "ActionType",
    "AgentRunner",
    "CoordinateSpace",
    "FARA_GRID",
    "FREE",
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
    "extract_usage",
    "from_pixels",
    "parse_anthropic",
    "parse_gemini",
    "parse_openai_responses",
    "parse_xml_tool_calls",
    "to_pixels",
    "__version__",
]
