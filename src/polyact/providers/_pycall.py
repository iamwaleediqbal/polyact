"""Reading one ``name(key='value', ...)`` call out of model text.

UI-TARS, GLM's desktop agent and CogAgent all answer with a line that looks
like a Python call. It is parsed with :mod:`ast` and never evaluated: the text
came from a model, and running it would hand the model the interpreter.

The fallback matters as much as the parser. These models write
``type(content='it's here')`` — an unescaped quote — and put real newlines
inside string arguments, and neither is valid Python. The reference parsers
patch the string up with regexes before parsing; here the same cases are read
directly, so a typing action that contains an apostrophe is still a typing
action and not a parse failure charged to the model.
"""

from __future__ import annotations

import ast
import re
from typing import Any

_CALL = re.compile(r"^\s*([\w.]+)\s*\((.*)\)\s*$", re.DOTALL)
# key='value' pairs, where a value ends at a quote that is followed by the next
# key or by the end of the argument list — not at the first quote inside it.
_KWARG = re.compile(
    r"(\w+)\s*=\s*(?:'(.*?)'|\"(.*?)\")\s*(?=,\s*\w+\s*=|$)", re.DOTALL
)


class CallError(ValueError):
    """The text is not a call this module can read."""


def dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def literal(node: ast.AST) -> Any:
    """The value of an argument, if it is a literal. Raises ``ValueError`` if not."""
    return ast.literal_eval(node)


def parse_call(source: str) -> tuple[str, list[Any], dict[str, Any]]:
    """``(name, positional, keyword)`` for one call, or :class:`CallError`."""
    source = source.strip()
    try:
        node = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError):
        return _lenient(source)
    if isinstance(node, ast.Name):  # a bare word, eg `END`
        return node.id, [], {}
    if not isinstance(node, ast.Call):
        raise CallError("not a function call")
    name = dotted_name(node.func)
    if name is None:
        raise CallError("call target is not a name")
    positional = [_value(arg) for arg in node.args]
    keyword = {kw.arg: _value(kw.value) for kw in node.keywords if kw.arg}
    return name, positional, keyword


def _value(node: ast.AST) -> Any:
    try:
        return literal(node)
    except (ValueError, SyntaxError):
        # Not a literal: a nested call, a name. Kept as its source text so the
        # trace shows what the model wrote.
        return ast.unparse(node)


def _lenient(source: str) -> tuple[str, list[Any], dict[str, Any]]:
    match = _CALL.match(source)
    if not match:
        raise CallError("not a function call")
    name, body = match.group(1), match.group(2).strip()
    if not body:
        return name, [], {}
    keyword: dict[str, Any] = {}
    covered = 0
    for found in _KWARG.finditer(body):
        value = found.group(2) if found.group(2) is not None else found.group(3)
        keyword[found.group(1)] = _unescape(value)
        covered = found.end()
    if not keyword or body[covered:].strip(" ,"):
        raise CallError("arguments could not be read")
    return name, [], keyword


def _unescape(value: str) -> str:
    return (
        value.replace("\\n", "\n").replace("\\t", "\t").replace("\\'", "'").replace('\\"', '"')
    )
