"""One task, four providers, one schema.

Every parser test below describes the *same intent*: click the middle of a
1920x1080 screen. If normalisation works, all four land on the same pixel.
"""

from polyact import (
    ActionType,
    CoordinateSpace,
    Screen,
    parse_anthropic,
    parse_gemini,
    parse_openai_responses,
    parse_xml_tool_calls,
)
from polyact.coordinates import FARA_GRID

SCREEN = Screen(1920, 1080)
CENTRE = (960, 540)


def test_openai_click():
    payload = {
        "output": [
            {
                "type": "reasoning",
                "summary": [],
            },
            {
                "type": "computer_call",
                "call_id": "call_abc123",
                "action": {"type": "click", "button": "left", "x": 960, "y": 540},
                "pending_safety_checks": [],
            },
        ]
    }
    (action,) = parse_openai_responses(payload, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point == CENTRE
    assert action.call_id == "call_abc123"
    assert action.space is CoordinateSpace.PIXEL


def test_openai_right_click_is_its_own_action_type():
    payload = {
        "output": [
            {
                "type": "computer_call",
                "call_id": "c1",
                "action": {"type": "click", "button": "right", "x": 10, "y": 10},
            }
        ]
    }
    (action,) = parse_openai_responses(payload, SCREEN)
    assert action.type is ActionType.RIGHT_CLICK
    assert action.metadata["button"] == "right"


def test_openai_safety_checks_are_surfaced_not_swallowed():
    payload = {
        "output": [
            {
                "type": "computer_call",
                "call_id": "c1",
                "action": {"type": "click", "x": 1, "y": 1},
                "pending_safety_checks": [{"id": "cu_sc_1", "code": "malicious_instructions"}],
            }
        ]
    }
    (action,) = parse_openai_responses(payload, SCREEN)
    assert action.metadata["pending_safety_checks"][0]["code"] == "malicious_instructions"


def test_anthropic_click():
    payload = {
        "content": [
            {"type": "text", "text": "I will click the button."},
            {
                "type": "tool_use",
                "id": "toolu_01A",
                "name": "computer",
                "input": {"action": "left_click", "coordinate": [960, 540]},
            },
        ]
    }
    (action,) = parse_anthropic(payload, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point == CENTRE
    # The id has to survive: sending back one Anthropic did not issue is a 400.
    assert action.call_id == "toolu_01A"


def test_anthropic_key_chord_is_split_into_keys():
    payload = {
        "content": [
            {
                "type": "tool_use",
                "id": "t1",
                "name": "computer",
                "input": {"action": "key", "text": "ctrl+shift+t"},
            }
        ]
    }
    (action,) = parse_anthropic(payload, SCREEN)
    assert action.type is ActionType.KEY
    assert action.keys == ("ctrl", "shift", "t")
    # `text` is the transport, not the payload, so it is not left in `text`
    assert action.text is None


def test_anthropic_drag_reverses_start_and_destination():
    payload = {
        "content": [
            {
                "type": "tool_use",
                "id": "t1",
                "name": "computer",
                "input": {
                    "action": "left_click_drag",
                    "start_coordinate": [100, 100],
                    "coordinate": [400, 400],
                },
            }
        ]
    }
    (action,) = parse_anthropic(payload, SCREEN)
    assert action.type is ActionType.DRAG
    assert action.point == (100, 100)
    assert action.end_point == (400, 400)


def test_anthropic_scroll_direction_becomes_a_vector():
    payload = {
        "content": [
            {
                "type": "tool_use",
                "id": "t1",
                "name": "computer",
                "input": {
                    "action": "scroll",
                    "coordinate": [500, 500],
                    "scroll_direction": "down",
                    "scroll_amount": 3,
                },
            }
        ]
    }
    (action,) = parse_anthropic(payload, SCREEN)
    assert action.scroll == (0, 3)


def test_gemini_click_is_normalised_to_the_same_pixel():
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Clicking."},
                        {"functionCall": {"name": "click_at", "args": {"x": 500, "y": 500}}},
                    ]
                }
            }
        ]
    }
    (action,) = parse_gemini(payload, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.space is CoordinateSpace.NORMALIZED_1000
    assert action.raw_point == (500.0, 500.0)
    assert action.point == CENTRE


def test_gemini_non_coordinate_function_is_not_treated_as_normalised():
    # scroll_document takes no point. Treating the whole provider as 0-1000
    # is what turns a page scroll into a fractional pixel scroll.
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "scroll_document",
                                "args": {"direction": "down", "scroll_amount": 3},
                            }
                        }
                    ]
                }
            }
        ]
    }
    (action,) = parse_gemini(payload, SCREEN)
    assert action.space is CoordinateSpace.PIXEL
    assert action.point is None
    assert action.scroll == (0, 3)


def test_xml_tool_call_from_a_text_only_checkpoint():
    text = 'Let me click that.\n<tool_call>{"name": "click", "arguments": {"x": 500, "y": 500}}</tool_call>'
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point == CENTRE


def test_truncated_xml_block_is_a_model_failure_not_an_exception():
    # The checkpoint hit its output cap mid-object. This is data about the
    # model. Raising here would have the harness log it as infrastructure and
    # quietly remove the attempt from the model's score.
    #
    # No closing tag, because that is what truncation looks like: the model
    # stopped mid-object and never got to emit one. This test used to append
    # `</tool_call>` to the truncated JSON, which made it assert on a string
    # the failure it is named for cannot produce — and the real case, with the
    # tag genuinely absent, matched no blocks at all and returned nothing.
    text = '<tool_call>{"name": "click", "arguments": {"x": 500, "y":'
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.type is ActionType.UNKNOWN
    assert "parse_error" in action.metadata
    assert action.metadata["raw_block"].startswith('{"name": "click"')


def test_a_closed_block_is_still_parsed_normally():
    # Making the closing tag optional must not make it meaningless.
    text = '<tool_call>{"name": "click", "arguments": {"x": 500, "y": 500}}</tool_call>'
    (action,) = parse_xml_tool_calls(text, SCREEN)
    assert action.type is ActionType.CLICK
    assert action.point == CENTRE


def test_multiple_blocks_in_one_turn():
    text = (
        '<tool_call>{"name": "click", "arguments": {"x": 0, "y": 0}}</tool_call>'
        '<tool_call>{"name": "type", "arguments": {"text": "hello"}}</tool_call>'
    )
    actions = parse_xml_tool_calls(text, SCREEN)
    assert [a.type for a in actions] == [ActionType.CLICK, ActionType.TYPE]
    assert actions[1].text == "hello"


def test_xml_accepts_every_spelling_of_a_point():
    for args in (
        '{"x": 500, "y": 500}',
        '{"coordinate": [500, 500]}',
        '{"point": [500, 500]}',
    ):
        text = f'<tool_call>{{"name": "click", "arguments": {args}}}</tool_call>'
        (action,) = parse_xml_tool_calls(text, SCREEN)
        assert action.point == CENTRE, args


def test_a_point_missing_its_y_is_not_an_exception():
    # `x` with no `y` anywhere used to reach `to_pixels` as `(500, None)` and
    # raise a TypeError out of the parser, which the harness would then log as
    # infrastructure and drop from the model's score. It is a malformed call:
    # data about the model, graded as such.
    #
    # `y` alone never crashed, and that asymmetry was the tell.
    for args in ('{"x": 500}', '{"y": 500}'):
        text = f'<tool_call>{{"name": "click", "arguments": {args}}}</tool_call>'
        (action,) = parse_xml_tool_calls(text, SCREEN)
        assert action.type is ActionType.CLICK, args
        assert action.point is None, args


def test_fixed_grid_checkpoint_lands_on_the_same_pixel():
    # Fara answers in its own 1428x896 canvas whatever screenshot it was sent.
    # Its centre is (714, 448), which must resolve to the real screen centre.
    text = '<tool_call>{"name": "click", "arguments": {"x": 714, "y": 448}}</tool_call>'
    (action,) = parse_xml_tool_calls(
        text, SCREEN, space=CoordinateSpace.FIXED_GRID, grid=FARA_GRID
    )
    assert action.point == CENTRE


def test_all_four_providers_agree_on_the_same_intent():
    openai = parse_openai_responses(
        {"output": [{"type": "computer_call", "call_id": "c", "action": {"type": "click", "x": 960, "y": 540}}]},
        SCREEN,
    )[0]
    anthropic = parse_anthropic(
        {"content": [{"type": "tool_use", "id": "t", "name": "computer",
                      "input": {"action": "left_click", "coordinate": [960, 540]}}]},
        SCREEN,
    )[0]
    gemini = parse_gemini(
        {"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "click_at", "args": {"x": 500, "y": 500}}}]}}]},
        SCREEN,
    )[0]
    qwen = parse_xml_tool_calls(
        '<tool_call>{"name": "click", "arguments": {"x": 500, "y": 500}}</tool_call>', SCREEN
    )[0]

    assert {a.point for a in (openai, anthropic, gemini, qwen)} == {CENTRE}
    assert {a.type for a in (openai, anthropic, gemini, qwen)} == {ActionType.CLICK}
