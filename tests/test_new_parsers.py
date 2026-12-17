"""Behaviour of the parsers that the documented examples do not reach.

The fixtures under ``tests/fixtures`` are the happy path: responses copied from
official sources. These are the cases around them, built from the fields those
sources document — the bad output above all, because a parser that raises on a
model's mistake turns it into an infrastructure error and removes the attempt
from that model's score.
"""

import pytest

from polyact import (
    ActionType,
    CoordinateSpace,
    Resize,
    Screen,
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

SCREEN = Screen(1920, 1080)
N1000 = CoordinateSpace.NORMALIZED_1000


# --- garbled and truncated output: never an exception ----------------------

GARBAGE = [
    "",
    "I think I should click the button.",
    "Action:",
    "Action: click(start_box='(100,",
    "<tool_call>{\"name\": \"computer_use\", \"arguments\": {\"action\": \"left_cl",
    "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_cl",
    "```python\npyautogui.click(x=100, y=",
    "Grounded Operation: CLICK(box=[[219,186",
    "{\"action\": \"click_absolute\", \"x\": 9",
    "Action: {'action_type': 'click', 'box_2d': [[1, 2",
    "<seed:tool_call><function name=\"click\"><parameter name=\"point\" string=\"tr",
    "\x00�]]}{{((",
    "pyautogui.click(" + "(" * 300,
]

TEXT_PARSERS = [
    lambda t: parse_xml_tool_calls(t, SCREEN),
    lambda t: parse_ui_tars(t, SCREEN),
    lambda t: parse_pyautogui(t, SCREEN),
    lambda t: parse_glm(t, SCREEN),
    lambda t: parse_cogagent(t, SCREEN),
    lambda t: parse_json_actions(t, SCREEN, space=N1000),
]


@pytest.mark.parametrize("text", GARBAGE)
def test_no_text_parser_raises_on_bad_output(text):
    for parse in TEXT_PARSERS:
        for action in parse(text):
            # Whatever came back is a well-formed action, and one that could
            # not be read says why.
            assert isinstance(action.type, ActionType)
            if action.type is ActionType.UNKNOWN and action.raw_name == "<unparseable>":
                assert action.metadata["parse_error"]


@pytest.mark.parametrize(
    "parse, text",
    [
        (parse_ui_tars, "Thought: x\nAction: click(start_box='(100,"),
        (parse_pyautogui, "```python\npyautogui.click(x=100, y=\n```"),
        (parse_cogagent, "Grounded Operation: CLICK(box=[[219,186"),
        (parse_glm, "Action: {'action_type': 'click', 'box_2d': [[1, 2"),
    ],
)
def test_a_truncated_action_is_a_model_failure_in_the_trace(parse, text):
    (action,) = parse(text, SCREEN)
    assert action.type is ActionType.UNKNOWN
    assert action.metadata["parse_error"]


def test_a_truncated_fence_still_yields_the_complete_lines_before_it():
    # The response hit its output limit inside the code block.
    text = "```python\npyautogui.click(x=10, y=20)\npyautogui.write('hel"
    first, second = parse_pyautogui(text, SCREEN)
    assert first.type is ActionType.CLICK and first.point == (10, 20)
    assert second.type is ActionType.UNKNOWN


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"output": None},
        {"output": ["junk", {"type": "computer_call", "action": "click"}]},
        {"output": [{"type": "computer_call", "actions": [{"type": "click", "x": "a"}]}]},
        {"output": [{"type": "function_call", "name": "computer_use", "arguments": "{bad"}]},
    ],
)
def test_openai_never_raises_on_a_malformed_payload(payload):
    for action in parse_openai_responses(payload, SCREEN):
        assert isinstance(action.type, ActionType)


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": "{"}}]}}]},
        {"choices": [{"message": {"tool_calls": [{"id": "x"}]}}]},
        {"choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}}]},
        {"choices": [{}]},
    ],
)
def test_chat_completions_bad_arguments_are_unknown_actions(payload):
    actions = parse_chat_completions(payload, SCREEN, space=N1000)
    assert all(a.type is ActionType.UNKNOWN for a in actions)
    assert all(a.metadata["parse_error"] for a in actions)


# --- OpenAI -----------------------------------------------------------------

def test_openai_reads_the_single_action_shape_and_the_batch_the_same_way():
    action = {"type": "click", "button": "left", "x": 405, "y": 157}
    old = parse_openai_responses(
        {"output": [{"type": "computer_call", "call_id": "c", "action": action}]}, SCREEN)
    new = parse_openai_responses(
        {"output": [{"type": "computer_call", "call_id": "c", "actions": [action]}]}, SCREEN)
    assert old[0].point == new[0].point == (405, 157)


def test_openai_modifier_keys_are_not_a_keypress():
    payload = {"output": [{"type": "computer_call", "call_id": "c", "actions": [
        {"type": "click", "button": "left", "x": 405, "y": 157, "keys": ["SHIFT"]}]}]}
    (action,) = parse_openai_responses(payload, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.keys == ()
    assert action.metadata["modifiers"] == ["SHIFT"]


def test_openai_drag_path_as_objects_or_as_pairs():
    for path in ([{"x": 10, "y": 20}, {"x": 30, "y": 40}], [[10, 20], [30, 40]]):
        payload = {"output": [{"type": "computer_call", "call_id": "c",
                               "actions": [{"type": "drag", "path": path}]}]}
        (action,) = parse_openai_responses(payload, SCREEN)
        assert (action.point, action.end_point) == ((10, 20), (30, 40))


def test_openai_wheel_button_is_a_middle_click():
    payload = {"output": [{"type": "computer_call", "call_id": "c", "actions": [
        {"type": "click", "button": "wheel", "x": 1, "y": 2}]}]}
    assert parse_openai_responses(payload, SCREEN)[0].type is ActionType.MIDDLE_CLICK


# --- Anthropic --------------------------------------------------------------

def _toolset(name, data):
    return {"content": [{"type": "tool_use", "id": "t", "name": name,
                         "toolset_name": "computer", "input": data}]}


def test_anthropic_text_on_a_click_is_a_modifier_not_text():
    (action,) = parse_anthropic(_toolset("left_click", {"coordinate": [500, 300], "text": "shift"}),
                                SCREEN)
    assert action.type is ActionType.CLICK
    assert action.text is None
    assert action.metadata["modifiers"] == "shift"


def test_anthropic_key_repeat_is_kept():
    (action,) = parse_anthropic(_toolset("key", {"text": "Tab", "repeat": 4}), SCREEN)
    assert action.keys == ("Tab",)
    assert action.metadata["repeat"] == 4


def test_anthropic_zoom_region_is_a_box():
    (action,) = parse_anthropic(_toolset("zoom", {"region": [100, 200, 400, 350]}), SCREEN)
    assert action.type is ActionType.ZOOM
    assert action.point == (250, 275)
    assert action.metadata["raw_box"] == [100, 200, 400, 350]


def test_anthropic_another_toolset_is_not_read_as_screen_pixels():
    # The browser toolset reuses member names and has its own coordinate frame.
    payload = {"content": [{"type": "tool_use", "id": "t", "name": "left_click",
                            "toolset_name": "browser", "input": {"coordinate": [5, 5]}}]}
    (action,) = parse_anthropic(payload, SCREEN)
    assert action.type is ActionType.UNKNOWN
    assert action.point is None
    assert action.metadata["toolset_name"] == "browser"


@pytest.mark.parametrize(
    "name, kind",
    [
        ("right_click", ActionType.RIGHT_CLICK),
        ("middle_click", ActionType.MIDDLE_CLICK),
        ("double_click", ActionType.DOUBLE_CLICK),
        ("triple_click", ActionType.TRIPLE_CLICK),
        ("mouse_move", ActionType.MOVE),
        ("left_mouse_down", ActionType.MOUSE_DOWN),
        ("left_mouse_up", ActionType.MOUSE_UP),
        ("cursor_position", ActionType.CURSOR_POSITION),
        ("hold_key", ActionType.KEY),
        ("wait", ActionType.WAIT),
    ],
)
def test_every_anthropic_toolset_member_has_a_type(name, kind):
    assert parse_anthropic(_toolset(name, {}), SCREEN)[0].type is kind


# --- Gemini -----------------------------------------------------------------

def _gemini(name, args):
    return {"candidates": [{"content": {"parts": [{"functionCall": {"name": name, "args": args}}]}}]}


def test_gemini_new_names_are_on_the_grid_too():
    # `click` has no `_at` suffix. Read as pixels it lands at (500, 500), in
    # the top-left quarter of the screen, and nothing raises.
    (action,) = parse_gemini(_gemini("click", {"x": 500, "y": 500}), SCREEN)
    assert action.space == N1000
    assert action.point == (960, 540)


def test_gemini_drag_in_both_documented_spellings():
    docs = _gemini("drag_and_drop", {"start_x": 100, "start_y": 100, "end_x": 500, "end_y": 500})
    repo = _gemini("drag_and_drop", {"x": 100, "y": 100, "destination_x": 500, "destination_y": 500})
    for payload in (docs, repo):
        (action,) = parse_gemini(payload, SCREEN)
        assert (action.point, action.end_point) == ((192, 108), (960, 540))


def test_gemini_hotkey_list_and_key_combination_string():
    (new,) = parse_gemini(_gemini("hotkey", {"keys": ["control", "a"]}), SCREEN)
    (old,) = parse_gemini(_gemini("key_combination", {"keys": "Control+A"}), SCREEN)
    assert new.keys == ("control", "a")
    assert old.keys == ("Control", "A")


def test_gemini_scroll_magnitude_is_converted_along_its_axis():
    args = {"x": 500, "y": 500, "direction": "down", "magnitude": 400}
    (down,) = parse_gemini(_gemini("scroll_at", args), SCREEN)
    (right,) = parse_gemini(_gemini("scroll_at", {**args, "direction": "right"}), SCREEN)
    assert down.scroll == (0, 432)      # 400/1000 of 1080
    assert right.scroll == (768, 0)     # 400/1000 of 1920
    assert down.metadata["scroll_unit"] == "pixels"


def test_gemini_call_id_is_carried_when_the_api_issues_one():
    payload = {"steps": [{"type": "function_call", "id": "call_98231", "name": "click",
                          "arguments": {"x": 1, "y": 1}}]}
    assert parse_gemini(payload, SCREEN)[0].call_id == "call_98231"


# --- text tool calls --------------------------------------------------------

def test_the_action_inside_computer_use_is_the_action():
    # Read by tool name, every Qwen-family call is "computer_use" and none of
    # them is recognised.
    text = ('<tool_call>\n{"name": "computer_use", "arguments": '
            '{"action": "key", "keys": ["ctrl", "c"]}}\n</tool_call>')
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.type is ActionType.KEY
    assert action.raw_name == "key"
    assert action.keys == ("ctrl", "c")
    assert action.metadata["tool"] == "computer_use"


def test_qwen_scroll_pixels_positive_is_up():
    text = ('<tool_call>\n{"name": "computer_use", "arguments": '
            '{"action": "scroll", "coordinate": [500, 500], "pixels": -300}}\n</tool_call>')
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.scroll == (0, 300)
    assert action.metadata["scroll_unit"] == "pixels"


def test_terminate_is_a_finish_with_its_status():
    text = ('<tool_call>\n{"name": "computer_use", "arguments": '
            '{"action": "terminate", "status": "success"}}\n</tool_call>')
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.type is ActionType.FINISH
    assert action.metadata["status"] == "success"


def test_a_single_quoted_tool_call_is_read():
    # Fara's reference parser falls back to a Python literal for this.
    text = ("<tool_call>\n{'name': 'computer_use', 'arguments': "
            "{'action': 'left_click', 'coordinate': [714, 448]}}\n</tool_call>")
    (action,) = parse_xml_tool_calls(
        text, Screen(1440, 900), space=CoordinateSpace.RESIZED_PIXEL,
        resize=Resize(28, 3136, 12845056))
    assert action.point == (720, 450)


def test_a_box_in_a_coordinate_field_becomes_its_centre():
    text = ('<tool_call>\n{"name": "mobile_use", "arguments": '
            '{"action": "click", "coordinate": [400, 400, 600, 600]}}\n</tool_call>')
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.raw_point == (500.0, 500.0)
    assert action.point == (960, 540)
    assert action.metadata["raw_box"] == [400, 400, 600, 600]


# --- UI-TARS ----------------------------------------------------------------

@pytest.mark.parametrize(
    "spelling",
    [
        "click(start_box='(500,500)')",
        "click(start_box='<|box_start|>(500,500)<|box_end|>')",
        "click(point='<point>500 500</point>')",
        "click(start_box='<bbox>400 400 600 600</bbox>')",
        "click(start_box='[400, 400, 600, 600]')",
    ],
)
def test_ui_tars_reads_every_documented_spelling_of_a_position(spelling):
    (action,) = parse_ui_tars(f"Thought: x\nAction: {spelling}", SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point == (960, 540)


def test_ui_tars_an_apostrophe_in_typed_text_is_not_a_parse_failure():
    (action,) = parse_ui_tars("Thought: x\nAction: type(content='it's here')", SCREEN)
    assert action.type is ActionType.TYPE
    assert action.text == "it's here"


def test_ui_tars_escapes_in_typed_text_are_decoded():
    (action,) = parse_ui_tars("Action: type(content='line one\\nline two')", SCREEN)
    assert action.text == "line one\nline two"


def test_ui_tars_only_the_last_action_label_is_the_action():
    text = "Thought: The Action: label appears in my reasoning.\nAction: wait()"
    (action,) = parse_ui_tars(text, SCREEN)
    assert action.type is ActionType.WAIT


def test_ui_tars_hotkey_keys_are_separated_by_a_space():
    (action,) = parse_ui_tars("Action: hotkey(key='ctrl shift t')", SCREEN)
    assert action.keys == ("ctrl", "shift", "t")


def test_ui_tars_press_holds_a_key_and_release_lets_go():
    down, up = parse_ui_tars("Action: press(key='ctrl')\n\nrelease(key='ctrl')", SCREEN)
    assert (down.type, up.type) == (ActionType.KEY_DOWN, ActionType.KEY_UP)


def test_ui_tars_finished_carries_its_report():
    (action,) = parse_ui_tars("Action: finished(content='Done: 3 files renamed')", SCREEN)
    assert action.type is ActionType.FINISH
    assert action.text == "Done: 3 files renamed"


def test_ui_tars_drag_has_both_ends():
    (action,) = parse_ui_tars(
        "Action: drag(start_box='(100,100)', end_box='(500,500)')", SCREEN)
    assert (action.point, action.end_point) == ((192, 108), (960, 540))


def test_ui_tars_text_with_no_action_is_narration():
    assert parse_ui_tars("Thought: I am not sure what to do next.", SCREEN) == []


# --- pyautogui --------------------------------------------------------------

def test_pyautogui_code_is_read_not_run():
    # If any of this executed, the test process would not survive to assert.
    code = "```python\nimport os\nos.system('exit 1')\n__import__('sys').exit(1)\n```"
    actions = parse_pyautogui(code, SCREEN)
    assert [a.type for a in actions] == [ActionType.UNKNOWN, ActionType.UNKNOWN]
    assert actions[0].raw_name == "os.system"


def test_pyautogui_positional_arguments_follow_the_real_signatures():
    code = (
        "```python\n"
        "pyautogui.click(100, 200)\n"
        "pyautogui.scroll(-10, 300, 400)\n"
        "pyautogui.moveTo(5, 6, 0.5)\n"
        "pyautogui.write('hello', 0.1)\n"
        "```"
    )
    click, scroll, move, write = parse_pyautogui(code, SCREEN)
    assert click.point == (100, 200)
    assert scroll.point == (300, 400) and scroll.scroll == (0, 10)
    assert move.type is ActionType.MOVE and move.point == (5, 6)
    assert write.text == "hello"


def test_pyautogui_scroll_positive_is_up():
    (action,) = parse_pyautogui("pyautogui.scroll(10)", SCREEN)
    assert action.scroll == (0, -10)
    assert action.metadata["scroll_unit"] == "clicks"


@pytest.mark.parametrize(
    "code, kind",
    [
        ("pyautogui.doubleClick(x=1, y=2)", ActionType.DOUBLE_CLICK),
        ("pyautogui.rightClick(x=1, y=2)", ActionType.RIGHT_CLICK),
        ("pyautogui.middleClick(x=1, y=2)", ActionType.MIDDLE_CLICK),
        ("pyautogui.tripleClick(x=1, y=2)", ActionType.TRIPLE_CLICK),
        ("pyautogui.click(x=1, y=2, clicks=2)", ActionType.DOUBLE_CLICK),
        ("pyautogui.click(x=1, y=2, button='right')", ActionType.RIGHT_CLICK),
        ("pyautogui.moveTo(x=1, y=2)", ActionType.MOVE),
        ("pyautogui.press('enter')", ActionType.KEY),
        ("pyautogui.hotkey('ctrl', 'c')", ActionType.KEY),
        ("pyautogui.keyDown('shift')", ActionType.KEY_DOWN),
        ("pyautogui.keyUp('shift')", ActionType.KEY_UP),
        ("pyautogui.typewrite('x')", ActionType.TYPE),
        ("computer.wait()", ActionType.WAIT),
        ("computer.triple_click(1, 2)", ActionType.TRIPLE_CLICK),
        ("mobile.home()", ActionType.HOME),
        ("mobile.back()", ActionType.BACK),
    ],
)
def test_pyautogui_calls_map_to_types(code, kind):
    (action,) = parse_pyautogui(code, SCREEN)
    assert action.type is kind


def test_pyautogui_drag_to_names_only_where_it_ends():
    (action,) = parse_pyautogui("pyautogui.dragTo(300, 400, 2, button='left')", SCREEN)
    assert action.type is ActionType.DRAG
    assert action.point is None
    assert action.end_point == (300, 400)


def test_pyautogui_a_variable_argument_is_reported_not_resolved():
    (action,) = parse_pyautogui("```python\npyautogui.click(x, y)\n```", SCREEN)
    assert action.type is ActionType.UNKNOWN
    assert "literal" in action.metadata["parse_error"]


def test_pyautogui_a_loop_is_reported_not_unrolled():
    (action,) = parse_pyautogui(
        "```python\nfor i in range(3):\n    pyautogui.press('a')\n```", SCREEN)
    assert action.type is ActionType.UNKNOWN
    assert action.raw_name == "For"


def test_pyautogui_osworld_bare_commands():
    done, fail, wait = (parse_pyautogui(f"```{word}```", SCREEN)[0]
                        for word in ("DONE", "FAIL", "WAIT"))
    assert done.type is ActionType.FINISH and done.metadata["status"] == "success"
    assert fail.type is ActionType.FINISH and fail.metadata["status"] == "failure"
    assert wait.type is ActionType.WAIT


def test_pyautogui_prose_around_unfenced_code_is_ignored():
    text = "Action: Click on the suggestion.\nassistantos\npyautogui.click(x=0.5, y=0.5)"
    (action,) = parse_pyautogui(text, SCREEN, space=CoordinateSpace.NORMALIZED_1)
    assert action.point == (960, 540)


# --- boxes ------------------------------------------------------------------

def test_glm_mobile_box_becomes_its_centre_and_the_box_is_kept():
    text = 'Memory: none\nReason: tap it\nAction: {"action_type": "click", "box_2d": [[400, 400, 600, 600]]}'
    (action,) = parse_glm(text, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point == (960, 540)
    assert action.metadata["raw_box"] == [400, 400, 600, 600]


def test_glm_box_tokens_wrap_the_action_not_a_box():
    text = "I will click.<|begin_of_box|>left_click(start_box='[500, 500]')<|end_of_box|>"
    (action,) = parse_glm(text, SCREEN)
    assert action.point == (960, 540)


def test_cogagent_with_no_grounded_operation_is_narration():
    assert parse_cogagent("Action: I would click the button.", SCREEN) == []


def test_cogagent_type_carries_its_text():
    text = "Grounded Operation: TYPE(box=[[400,400,600,600]], text='hello', element_info='Search')"
    (action,) = parse_cogagent(text, SCREEN)
    assert action.type is ActionType.TYPE
    assert action.text == "hello"
    assert action.point == (960, 540)


def test_json_action_as_a_python_dict():
    # ShowUI writes a dict literal, with None and single quotes, not JSON.
    text = "{'action': 'CLICK', 'value': None, 'position': [0.5, 0.5]}"
    (action,) = parse_json_actions(text, SCREEN, space=CoordinateSpace.NORMALIZED_1)
    assert action.type is ActionType.CLICK
    assert action.point == (960, 540)
