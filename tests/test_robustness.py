"""Nothing a model or a server sends makes a parser raise.

Every case here came from running the published 0.1.0 wheel against inputs its
own suite did not cover. The first half pins those cases. The second half is a
seeded fuzz over response bodies of the wrong shape, because the cases that
were found by hand are a sample of the ones that exist.
"""

from __future__ import annotations

import json
import random

import pytest

from polyact import (
    ActionType,
    AgentRunner,
    CoordinateSpace,
    NormalizedAction,
    Screen,
    TerminationReason,
    TurnResult,
    as_number,
    as_point,
    extract_usage,
    parse_anthropic,
    parse_any,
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

SCREEN = Screen(1920, 1080)
N1 = CoordinateSpace.NORMALIZED_1
PIXEL = CoordinateSpace.PIXEL
NAN, INF = float("nan"), float("inf")


def _well_formed(actions):
    assert isinstance(actions, list)
    for action in actions:
        assert isinstance(action, NormalizedAction)
        assert isinstance(action.type, ActionType)
        for point in (action.point, action.end_point):
            assert point is None or all(isinstance(v, int) for v in point)


# --- ShowUI ------------------------------------------------------------------
# https://huggingface.co/showlab/ShowUI-2B, read 2026-12-17.

SHOWUI_CARD = (
    "{'action': 'CLICK', 'value': None, 'position': [0.49, 0.42]},\n"
    "{'action': 'INPUT', 'value': 'weather for New York city', 'position': [0.49, 0.42]},\n"
    "{'action': 'ENTER', 'value': None, 'position': None}"
)


def test_showui_card_example_is_three_actions():
    click, typed, enter = parse_json_actions(SHOWUI_CARD, SCREEN, space=N1)
    assert click.type is ActionType.CLICK and click.point == (941, 454)
    assert typed.type is ActionType.TYPE
    assert typed.text == "weather for New York city"
    assert typed.point == (941, 454)
    assert enter.type is ActionType.KEY and enter.keys == ("enter",)


def test_showui_through_the_registry():
    actions = parse_any("showlab/ShowUI-2B", SHOWUI_CARD, SCREEN)
    assert [a.type for a in actions] == [ActionType.CLICK, ActionType.TYPE, ActionType.KEY]


def test_showui_answer_keeps_its_text():
    (action,) = parse_json_actions(
        "{'action': 'ANSWER', 'value': 'Paris', 'position': None}", SCREEN, space=N1)
    assert action.type is ActionType.FINISH
    assert action.text == "Paris"


def test_showui_scroll_direction_is_in_value():
    (action,) = parse_json_actions(
        "{'action': 'SCROLL', 'value': 'down', 'position': None}", SCREEN, space=N1)
    assert action.type is ActionType.SCROLL
    assert action.scroll == (0, 1)
    assert action.metadata["scroll_unit"] == "direction"


@pytest.mark.parametrize("name", ["SWIPE", "SELECT_TEXT"])
def test_showui_two_points_are_a_path_not_a_box(name):
    text = f"{{'action': '{name}', 'value': None, 'position': [[0.5, 0.8], [0.5, 0.2]]}}"
    (action,) = parse_json_actions(text, SCREEN, space=N1)
    assert action.type is ActionType.DRAG
    assert action.point == (960, 864)
    assert action.end_point == (960, 216)
    assert "raw_box" not in action.metadata


def test_showui_select_is_not_guessed_at():
    (action,) = parse_json_actions(
        "{'action': 'SELECT', 'value': 'Blue', 'position': [0.5, 0.5]}", SCREEN, space=N1)
    assert action.type is ActionType.UNKNOWN
    assert action.point == (960, 540)
    assert action.metadata["value"] == "Blue"


# --- several JSON actions in one response -------------------------------------

def test_a_json_array_is_one_action_per_element():
    text = '[{"action": "click", "x": 10, "y": 20}, {"action": "type", "text": "hello"}]'
    click, typed = parse_json_actions(text, SCREEN, space=PIXEL)
    assert click.type is ActionType.CLICK and click.point == (10, 20)
    assert typed.type is ActionType.TYPE and typed.text == "hello"


def test_a_json_array_inside_a_fence_with_prose_around_it():
    text = 'Plan:\n```json\n[{"action": "click", "x": 1, "y": 2},\n {"action": "wait"}]\n```\nDone.'
    click, wait = parse_json_actions(text, SCREEN, space=PIXEL)
    assert (click.type, wait.type) == (ActionType.CLICK, ActionType.WAIT)


def test_json_objects_separated_by_commas_with_no_brackets():
    text = '{"action": "click", "x": 1, "y": 2}, {"action": "wait"}'
    assert len(parse_json_actions(text, SCREEN, space=PIXEL)) == 2


def test_an_array_holding_something_that_is_not_an_object():
    click, nameless, number = parse_json_actions(
        '[{"action": "click", "x": 1, "y": 2}, {"a": 1}, 7]', SCREEN, space=PIXEL)
    assert click.type is ActionType.CLICK
    assert nameless.type is ActionType.UNKNOWN
    assert number.type is ActionType.UNKNOWN
    assert number.metadata["parse_error"] == "action is not an object"


# --- numbers that are not positions -------------------------------------------

@pytest.mark.parametrize("bad", [NAN, INF, -INF, 10**400])
def test_a_non_finite_coordinate_is_no_point_and_no_exception(bad):
    openai = {"output": [{"type": "computer_call", "call_id": "c",
                          "actions": [{"type": "click", "x": bad, "y": 5}]}]}
    anthropic = {"content": [{"type": "tool_use", "id": "t", "name": "left_click",
                              "toolset_name": "computer", "input": {"coordinate": [bad, 5]}}]}
    gemini = {"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "click", "args": {"x": bad, "y": 5}}}]}}]}
    for parse, payload in ((parse_openai_responses, openai), (parse_anthropic, anthropic),
                           (parse_gemini, gemini)):
        (action,) = parse(payload, SCREEN)
        assert action.type is ActionType.CLICK
        assert action.point is None


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_a_non_finite_literal_in_model_text(literal):
    # json.loads accepts all four.
    text = ('<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", '
            f'"coordinate": [{literal}, 5]}}}}</tool_call>')
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point is None
    (action,) = parse_json_actions(f'{{"action": "click", "x": {literal}, "y": 5}}',
                                   SCREEN, space=PIXEL)
    assert action.point is None


def test_a_non_finite_scroll_amount():
    for args in ({"scroll_x": NAN, "scroll_y": INF}, {"direction": "down", "amount": INF}):
        payload = {"output": [{"type": "computer_call", "call_id": "c",
                               "actions": [{"type": "scroll", "x": 1, "y": 2, **args}]}]}
        _well_formed(parse_openai_responses(payload, SCREEN))
    _well_formed(parse_pyautogui("pyautogui.scroll(1e400)", SCREEN))
    _well_formed(parse_gemini({"candidates": [{"content": {"parts": [{"functionCall": {
        "name": "scroll_at", "args": {"x": 5, "y": 5, "direction": "down",
                                       "magnitude": INF}}}]}}]}, SCREEN))


def test_the_number_readers_refuse_what_is_not_finite():
    assert as_number(NAN) is None
    assert as_number(INF) is None
    assert as_number(10**400) is None
    assert as_point([NAN, 5]) is None
    assert as_point("1" + "0" * 400 + ", 5") is None
    assert as_number(12) == 12.0


# --- a model stuck repeating itself --------------------------------------------

STUCK = ["(", "[", "{", "-", "~", "not ", "lambda:", "f(", "a.", "(("]
PREFIXES = ["", "Action: ", "Action: click(", "Action: click(start_box='", "Action: {",
            "Grounded Operation: ", "Grounded Operation: CLICK(box=", "pyautogui.click(",
            "```python\npyautogui.click(", "<tool_call>", "{'action':"]
TEXT_PARSERS = {
    "tool_call": lambda t: parse_xml_tool_calls(t, SCREEN),
    "ui_tars": lambda t: parse_ui_tars(t, SCREEN),
    "pyautogui": lambda t: parse_pyautogui(t, SCREEN),
    "glm": lambda t: parse_glm(t, SCREEN),
    "cogagent": lambda t: parse_cogagent(t, SCREEN),
    "json": lambda t: parse_json_actions(t, SCREEN, space=PIXEL),
}


@pytest.mark.parametrize("parser", sorted(TEXT_PARSERS))
@pytest.mark.parametrize("count", [200, 5000])
def test_deep_nesting_is_a_model_failure_not_a_memory_error(parser, count):
    for prefix in PREFIXES:
        for token in STUCK:
            for suffix in ("", ")" * 20, "'"):
                _well_formed(TEXT_PARSERS[parser](prefix + token * count + suffix))


REPEATS = ["Memory", '<parameter name="a" ', "\n ", "f(", "x='", "a='b', ", "Action: ", "' ,x",
           "<|begin_of_box|>", "pyautogui.click(x=1, y=2)\n", " ", "<tool_call> ", "x;"]


@pytest.mark.parametrize("parser", sorted(TEXT_PARSERS))
def test_a_long_repeated_response_is_read_in_linear_time(parser):
    # 0.1.0 took seconds on 40 kB of these: three patterns rescanned the rest
    # of the text from every position. The bound is loose on purpose. Linear
    # work is a few milliseconds here and the old behaviour was a hundred
    # times over it.
    import time

    started = time.perf_counter()
    for prefix in ("", "Action: click(", "Grounded Operation: CLICK(box=", "```python\n"):
        for token in REPEATS:
            for suffix in ("", ")", "')", "x"):
                text = prefix + token * (40_000 // len(token)) + suffix
                _well_formed(TEXT_PARSERS[parser](text))
    assert time.perf_counter() - started < 10


@pytest.mark.parametrize("parser", sorted(TEXT_PARSERS))
def test_doubled_braces_are_a_model_failure_not_a_type_error(parser):
    # The escaping of a prompt template, copied by the model. Python reads it
    # as a set holding a dict and raises TypeError.
    for text in ('{{"action": "left_click", "coordinate": [1, 2]}}',
                 '<tool_call>{{"name": "computer_use", "arguments": {}}}</tool_call>',
                 "Action: {{'action_type': 'click'}}", "Action: click(start_box={[1, 2]})",
                 "Grounded Operation: CLICK(box={{}})", "pyautogui.click({[1]: 2})",
                 "pyautogui.click(1, 2, clicks=[2])"):
        _well_formed(TEXT_PARSERS[parser](text))


@pytest.mark.parametrize("parser", sorted(TEXT_PARSERS))
def test_an_integer_too_long_to_read_does_not_raise(parser):
    # Over 4300 digits json.loads raises ValueError and not JSONDecodeError.
    digits = "9" * 5000
    for text in (f'{{"action": "click", "x": {digits}, "y": 1}}',
                 f'<tool_call>{{"name": "a", "arguments": {{"x": {digits}}}}}</tool_call>',
                 f'Action: {{"action_type": "click", "x": {digits}}}',
                 f"pyautogui.click({digits}, 1)",
                 f"Grounded Operation: CLICK(box=[[{digits},1,2,3]])",
                 "Grounded Operation: CLICK(box=[0x" + "f" * 6000 + ", x])",
                 f"Action: click(start_box='({digits},1)')"):
        _well_formed(TEXT_PARSERS[parser](text))
    arguments = f'{{"x": {digits}}}'
    chat = {"choices": [{"message": {"tool_calls": [
        {"id": "c", "function": {"name": "click", "arguments": arguments}}]}}]}
    (action,) = parse_chat_completions(chat, SCREEN, space=PIXEL)
    assert action.type is ActionType.UNKNOWN
    assert action.metadata["parse_error"]
    _well_formed(parse_openai_responses({"output": [
        {"type": "function_call", "name": "click", "arguments": arguments}]}, SCREEN))


def test_an_action_can_always_be_written_as_json():
    # A trace that cannot be saved is lost at the end of the run.
    values = "a={1}, b=b'x', c=2j, d=..., e=1e400, f={1: (2, 3)}, g=0x" + "f" * 6000
    actions = parse_pyautogui(f"pyautogui.click({values})", SCREEN)
    actions += parse_json_actions("{'action': 'click', 'x': 1, 'y': 2, 'z': {1}}", SCREEN,
                                  space=PIXEL)
    assert [a.type for a in actions] == [ActionType.CLICK, ActionType.CLICK]
    for action in actions:
        json.loads(json.dumps(action.to_dict(), allow_nan=False))
    metadata = actions[0].to_dict()["metadata"]
    assert metadata["a"] == "{1}" and metadata["b"] == "b'x'" and metadata["e"] == "inf"
    assert metadata["f"] == {"1": [2, 3]}


# --- response bodies of the wrong shape ----------------------------------------

JUNK = [None, 1, 1.5, True, "x", "", [], [1], [None], {}, {"a": 1}, [[1, 2]], NAN]


@pytest.mark.parametrize("junk", JUNK, ids=repr)
def test_a_body_of_the_wrong_shape_yields_no_actions(junk):
    bodies = [
        junk,
        {"output": junk}, {"output": [junk]},
        {"output": [{"type": "computer_call", "actions": junk}]},
        {"output": [{"type": "computer_call", "actions": [junk]}]},
        {"output": [{"type": "computer_call", "action": junk}]},
        {"output": [{"type": "computer_call", "actions": [{"type": junk, "x": junk, "y": junk,
                                                          "button": junk, "path": junk,
                                                          "keys": junk}]}]},
        {"output": [{"type": "computer_call", "actions": [{"type": "drag", "path": [junk, junk]}]}]},
        {"output": [{"type": "function_call", "name": junk, "arguments": junk}]},
        {"content": junk}, {"content": [junk]},
        {"content": [{"type": "tool_use", "name": junk, "input": junk, "toolset_name": junk}]},
        {"content": [{"type": "tool_use", "name": "computer",
                      "input": {"action": junk, "coordinate": junk, "text": junk}}]},
        {"candidates": junk}, {"candidates": [junk]}, {"candidates": [{"content": junk}]},
        {"candidates": [{"content": {"parts": junk}}]},
        {"candidates": [{"content": {"parts": [junk, {"functionCall": junk}]}}]},
        {"candidates": [{"content": {"parts": [{"functionCall": {"name": junk, "args": junk}}]}}]},
        {"candidates": [{"content": {"parts": [{"functionCall": {
            "name": "scroll_at", "args": {"x": junk, "y": junk, "direction": junk,
                                          "magnitude": junk}}}]}}]},
        {"steps": junk}, {"steps": [junk]},
        {"steps": [{"type": "function_call", "name": junk, "arguments": junk}]},
        {"choices": junk}, {"choices": [junk]}, {"choices": [{"message": junk}]},
        {"choices": [{"message": {"tool_calls": junk, "content": junk}}]},
        {"choices": [{"message": {"tool_calls": [junk]}}]},
        {"choices": [{"message": {"tool_calls": [{"id": junk, "function": junk}]}}]},
        {"choices": [{"message": {"tool_calls": [
            {"function": {"name": junk, "arguments": junk}}]}}]},
        {"choices": [{"message": {"function_call": {"name": junk, "arguments": junk}}}]},
        {"message": junk}, {"message": {"tool_calls": [{"function": {"arguments": junk}}]}},
    ]
    for body in bodies:
        _well_formed(parse_openai_responses(body, SCREEN))
        _well_formed(parse_anthropic(body, SCREEN))
        _well_formed(parse_gemini(body, SCREEN))
        _well_formed(parse_chat_completions(body, SCREEN, space=PIXEL))
        for provider in ("openai", "openrouter", "anthropic", "gemini"):
            extract_usage(body, provider)
            extract_usage({"usage": body, "usageMetadata": body}, provider)
            extract_usage({"usage": {"input_tokens": junk, "prompt_tokens_details": junk,
                                     "output_tokens": junk},
                           "usageMetadata": {"promptTokenCount": junk,
                                             "thoughtsTokenCount": junk}}, provider)


def test_usage_counts_are_always_integers():
    usage = extract_usage({"usage": {"prompt_tokens": "many", "completion_tokens": None,
                                     "prompt_tokens_details": {"cached_tokens": NAN}}}, "openai")
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (0, 0, 0)
    assert usage.total_tokens == 0


def _random_value(rng: random.Random, depth: int = 0):
    keys = ["output", "content", "candidates", "steps", "choices", "message", "type", "action",
            "actions", "name", "input", "arguments", "args", "function", "tool_calls", "parts",
            "functionCall", "x", "y", "coordinate", "path", "keys", "text", "button",
            "direction", "toolset_name", "id", "usage", "position", "value", "box_2d"]
    words = ["computer_call", "function_call", "tool_use", "click", "left_click", "drag",
             "scroll", "type", "computer", "key", "down", "{", "[1, 2]", '{"x": 1}', ""]
    roll = rng.random()
    if depth > 4 or roll < 0.35:
        return rng.choice([None, True, 0, -1, 7, 2.5, NAN, INF, 10**400, *words])
    if roll < 0.65:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {rng.choice(keys): _random_value(rng, depth + 1) for _ in range(rng.randrange(5))}


def test_random_bodies_never_raise():
    rng = random.Random(20261217)
    for _ in range(4000):
        body = _random_value(rng)
        _well_formed(parse_openai_responses(body, SCREEN))
        _well_formed(parse_anthropic(body, SCREEN))
        _well_formed(parse_gemini(body, SCREEN))
        _well_formed(parse_chat_completions(body, SCREEN, space=PIXEL))
        for provider in ("openai", "anthropic", "gemini"):
            extract_usage(body, provider)
        try:
            text = json.dumps(body)
        except (TypeError, ValueError):
            continue
        for parse in TEXT_PARSERS.values():
            _well_formed(parse(text))
            _well_formed(parse(f"Action: {text}"))
            _well_formed(parse(f"<tool_call>{text}</tool_call>"))


@pytest.mark.filterwarnings("error")
def test_model_text_does_not_leak_python_warnings():
    # Each of these makes the Python compiler warn about the source.
    for text in ("pyautogui.write('\\d+')", "Action: type(content='a\\qb')",
                 "<tool_call>{'name': 'x', 'arguments': {'text': '\\p'}}</tool_call>",
                 "{'action': 'INPUT', 'value': '\\G', 'position': None}",
                 "Action: {'action_type': 'type', 'text': '\\C'}"):
        for parse in TEXT_PARSERS.values():
            _well_formed(parse(text))


@pytest.mark.filterwarnings("error")
def test_random_text_never_raises():
    rng = random.Random(1217)
    pieces = ["Action: ", "click(", "start_box='", "(", ")", "[", "]", "{", "}", "'", '"', ",",
              "<tool_call>", "</tool_call>", "pyautogui.", "```", "\n", "\\", "1e400", "nan",
              "x=", "500", "Grounded Operation: ", "CLICK(box=[[", "<point>", "\x00", "，", "：",
              '"action"', ":", "<function=", "<parameter=", "<|box_start|>", "-", "0.5", " "]
    for _ in range(6000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 40)))
        for parse in TEXT_PARSERS.values():
            _well_formed(parse(text))


# --- the run loop ---------------------------------------------------------------

def _click():
    return NormalizedAction(type=ActionType.CLICK, provider="test", raw_name="click", point=(1, 1))


async def test_a_plain_function_is_a_valid_execute():
    done = []
    turns = iter([TurnResult(actions=[_click()]),
                  TurnResult(actions=[NormalizedAction(type=ActionType.FINISH, provider="test",
                                                       raw_name="done")])])

    async def step(_):
        return next(turns)

    result = await AgentRunner(step=step, execute=done.append).run()
    assert len(done) == 1
    assert result.termination_reason is TerminationReason.COMPLETED
    assert result.error is None


async def test_a_plain_function_is_a_valid_step():
    result = await AgentRunner(step=lambda _: TurnResult(text="finished", done=True)).run()
    assert result.termination_reason is TerminationReason.COMPLETED


async def test_a_bug_in_step_ends_the_run_and_keeps_the_trace():
    from polyact import Usage

    turns = iter([TurnResult(actions=[_click()], usage=Usage(input_tokens=100, output_tokens=10))])

    async def step(_):
        try:
            return next(turns)
        except StopIteration:
            raise KeyError("choices") from None

    result = await AgentRunner(step=step).run()
    assert result.termination_reason is TerminationReason.HARNESS_ERROR
    assert result.error == "KeyError: 'choices'"
    # What happened before the failure is still there.
    assert len(result.actions) == 1
    assert result.turns == 1
    assert result.usage.total_tokens == 110
    # And the attempt says nothing about the model.
    assert result.ok is False


async def test_a_transport_failure_in_step_is_still_a_transport_failure():
    from polyact import TransportError

    async def step(_):
        raise TransportError("502 from provider")

    result = await AgentRunner(step=step).run()
    assert result.termination_reason is TerminationReason.TRANSPORT_ERROR
    assert result.ok is False


async def test_a_step_that_returns_the_wrong_thing_is_a_harness_error():
    result = await AgentRunner(step=lambda _: None).run()
    assert result.termination_reason is TerminationReason.HARNESS_ERROR
    assert result.ok is False


async def test_cancelling_a_run_is_not_swallowed():
    import asyncio

    async def step(_):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await AgentRunner(step=step).run()


def test_pyautogui_raw_code_is_the_statement_as_written():
    # Sliced by byte offset from lines split once; a non-ASCII string before
    # the call is where a character offset would cut in the wrong place.
    code = ("```python\npyautogui.write('héllo wörld'); pyautogui.click(x=10,\n    y=20)\n"
            "pyautogui.press('enter')\n```")
    write, click, press = parse_pyautogui(code, SCREEN)
    assert write.metadata["raw_code"] == "pyautogui.write('héllo wörld')"
    assert click.metadata["raw_code"] == "pyautogui.click(x=10,\n    y=20)"
    assert click.point == (10, 20)
    assert press.metadata["raw_code"] == "pyautogui.press('enter')"


def test_glm_box_tokens_with_no_closing_token_fall_back_to_the_action_label():
    text = "<|begin_of_box|>Action: left_click(start_box='[500, 500]')"
    (action,) = parse_glm(text, SCREEN)
    assert action.point == (960, 540)


# --- Gemini usage ---------------------------------------------------------------

def test_gemini_tool_use_prompt_tokens_are_input():
    # Field names from https://ai.google.dev/api/generate-content#UsageMetadata.
    payload = {"usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10,
                                 "toolUsePromptTokenCount": 50, "thoughtsTokenCount": 5,
                                 "totalTokenCount": 165}}
    usage = extract_usage(payload, "gemini")
    assert usage.input_tokens == 150
    assert usage.total_tokens == 165
