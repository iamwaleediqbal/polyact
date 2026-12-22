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
import warnings
from typing import Any

_CALL = re.compile(r"^\s*([\w.]+)\s*\((.*)\)\s*$", re.DOTALL)
# key='value' pairs, where a value ends at a quote that is followed by the next
# key or by the end of the argument list — not at the first quote inside it.
# These are two anchored matches walked by hand in `_lenient`. As one pattern
# with a lazy value and a lookahead it took seconds on 40 kB of repeated text.
_KEY = re.compile(r"\s*(\w+)\s*=\s*(['\"])")
_NEXT = re.compile(r"\s*(?:,(?=\s*\w+\s*=)|$)")


class CallError(ValueError):
    """The text is not a call this module can read."""


def quiet_parse(source: str, mode: str = "exec") -> ast.AST:
    """``ast.parse`` without the warnings Python prints about the source.

    A model that writes a backslash before a letter that is not an escape, or
    ``1if x``, makes the compiler emit a
    ``SyntaxWarning``. It is a comment on the model's text, it is not this
    library's to pass on, and under ``-W error`` it would be an exception
    raised for something the model got wrong.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(source, mode=mode)


def quiet_literal(source: str) -> Any:
    """``ast.literal_eval`` of text, with the same warnings held back.

    Raises ``ValueError`` for ``{{"action": "click"}}``. Doubled braces are what
    a prompt template's escaping looks like when a model copies it, Python reads
    them as a set holding a dict, and ``literal_eval`` raises ``TypeError``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ast.literal_eval(source)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc


def dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def literal(node: ast.AST) -> Any:
    """The value of an argument, if it is a literal. Raises ``ValueError`` if not."""
    try:
        return ast.literal_eval(node)
    except TypeError as exc:  # an unhashable set member or dict key
        raise ValueError(str(exc)) from exc


def parse_call(source: str) -> tuple[str, list[Any], dict[str, Any]]:
    """``(name, positional, keyword)`` for one call, or :class:`CallError`."""
    source = source.strip()
    try:
        node = quiet_parse(source, mode="eval").body
    except (SyntaxError, ValueError):
        return _lenient(source)
    except (MemoryError, RecursionError) as exc:
        # A model stuck repeating a bracket or an operator nests deeper than
        # the Python parser will go. That is the model's output being wrong,
        # not this process running out of memory.
        raise CallError("expression is nested too deeply to read") from exc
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
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        # Not a literal: a nested call, a name. Kept as its source text so the
        # trace shows what the model wrote.
        try:
            return ast.unparse(node)
        except (RecursionError, ValueError):
            return "<expression that cannot be printed>"


def _lenient(source: str) -> tuple[str, list[Any], dict[str, Any]]:
    match = _CALL.match(source)
    if not match:
        raise CallError("not a function call")
    name, body = match.group(1), match.group(2).strip()
    if not body:
        return name, [], {}
    keyword: dict[str, Any] = {}
    position = 0
    while position < len(body):
        key = _KEY.match(body, position)
        if not key:
            raise CallError("arguments could not be read")
        quote, start = key.group(2), key.end()
        # The value ends at the first quote that is followed by the next key or
        # by the end of the arguments, which lets `content='it's here'` through.
        close = body.find(quote, start)
        while close != -1:
            after = _NEXT.match(body, close + 1)
            if after:
                break
            close = body.find(quote, close + 1)
        if close == -1:
            raise CallError("arguments could not be read")
        keyword[key.group(1)] = _unescape(body[start:close])
        position = after.end()
    if not keyword:
        raise CallError("arguments could not be read")
    return name, [], keyword


def _unescape(value: str) -> str:
    return (
        value.replace("\\n", "\n").replace("\\t", "\t").replace("\\'", "'").replace('\\"', '"')
    )
