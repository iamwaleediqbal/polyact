"""Chat Completions tool calls: OpenAI, OpenRouter, vLLM, Ollama.

This is the shape almost every open model is served in::

    {"choices": [{"message": {"tool_calls": [
        {"id": "call_abc123", "type": "function",
         "function": {"name": "computer_use",
                      "arguments": "{\\"action\\": \\"left_click\\", ...}"}}]}}]}

``arguments`` is a JSON *string* from OpenAI, OpenRouter and vLLM, and already
an object from Ollama's native endpoint. The API documents that the string is
not always valid JSON. When it is not, that is the model's failure, and it
comes back as an ``UNKNOWN`` action carrying the error rather than as an
exception the harness would log as infrastructure.

The envelope says nothing about what a coordinate means. The same
``{"coordinate": [500, 420]}`` is resized pixels from one checkpoint and a
0-1000 value from another, so ``space`` has no default here: the caller states
it, or uses :func:`polyact.parse_any`, which looks it up.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from ..coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from ..schema import NormalizedAction
from ._common import Frame, action_from_call, as_dict, as_list, unknown
from .qwen_xml import parse_xml_tool_calls

TextParser = Callable[..., list[NormalizedAction]]


def _messages(payload: dict):
    payload = as_dict(payload)
    for choice in as_list(payload.get("choices")):
        if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
            yield choice["message"]
    if isinstance(payload.get("message"), dict):  # Ollama /api/chat
        yield payload["message"]


def message_text(message: dict) -> str:
    """The assistant text of a message, whether a string or a list of parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def parse_chat_completions(
    payload: dict,
    screen: Screen,
    *,
    space: CoordinateSpace,
    grid: FixedGrid | None = None,
    resize: Resize | None = None,
    provider: str = "chat_completions",
    text_parser: TextParser | None = parse_xml_tool_calls,
) -> list[NormalizedAction]:
    """Actions from a Chat Completions payload.

    Structured ``tool_calls`` are read first. A message with none falls back to
    ``text_parser`` on its content, because a server without a tool-call parser
    for the checkpoint returns the call as text. Pass ``text_parser=None`` to
    turn that off.
    """
    frame = Frame(screen, space, grid, resize)
    actions: list[NormalizedAction] = []
    for message in _messages(payload):
        calls = list(as_list(message.get("tool_calls")))
        if not calls and isinstance(message.get("function_call"), dict):
            calls = [{"function": message["function_call"]}]  # deprecated single call

        for call in calls:
            function = (call or {}).get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                actions.append(unknown(provider, "<malformed>", "tool call has no function",
                                       tool_call=call))
                continue
            name = function.get("name") or ""
            raw = function.get("arguments")
            if isinstance(raw, str):
                try:
                    args = json.loads(raw) if raw.strip() else {}
                except (json.JSONDecodeError, RecursionError) as exc:
                    actions.append(unknown(provider, name or "<unnamed>", str(exc),
                                           raw_arguments=raw[:500], call_id=call.get("id")))
                    continue
            else:
                args = raw if raw is not None else {}
            actions.append(action_from_call(name, args, frame, provider, call_id=call.get("id")))

        if not calls and text_parser is not None:
            text = message_text(message)
            if text:
                actions.extend(
                    text_parser(text, screen, space=space, provider=provider,
                                grid=grid, resize=resize)
                )
    return actions
