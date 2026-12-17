"""The registry, and the one call built on it."""

import pytest

from polyact import (
    ActionType,
    CoordinateSpace,
    Resize,
    Screen,
    UnknownModelError,
    known_models,
    lookup,
    parse_any,
)

SCREEN = Screen(1920, 1080)


def test_an_unknown_model_is_refused_not_guessed():
    # The failure a wrong guess produces is silent: clicks in the wrong place
    # and nothing raised. So the lookup is where it has to be loud.
    with pytest.raises(UnknownModelError) as error:
        parse_any("somebody/brand-new-cua-9b", "click(1, 2)", SCREEN)
    assert "space=" in str(error.value)


def test_lookup_ignores_case_and_an_openrouter_suffix():
    assert lookup("qwen/qwen3-vl-30b-instruct:free").family == "qwen3-vl"
    assert lookup("QWEN/Qwen3-VL-8B-Instruct").family == "qwen3-vl"
    assert lookup("UI-TARS-1.5-7B").family == "ui-tars-1.5"


def test_two_versions_of_one_model_do_not_share_a_convention():
    # The same string from UI-TARS 1.0 and UI-TARS-1.5 means two places.
    text = "Thought: x\nAction: click(start_box='(500,500)')"
    (old,) = parse_any("bytedance-research/UI-TARS-7B-DPO", text, SCREEN)
    (new,) = parse_any("ByteDance-Seed/UI-TARS-1.5-7B", text, SCREEN)
    assert old.space == CoordinateSpace.NORMALIZED_1000 and old.point == (960, 540)
    assert new.space == CoordinateSpace.RESIZED_PIXEL and new.point == (497, 495)


def test_qwen25_and_qwen3_read_the_same_text_differently():
    text = (
        '<tool_call>\n{"name": "computer_use", "arguments": '
        '{"action": "left_click", "coordinate": [966, 546]}}\n</tool_call>'
    )
    (q25,) = parse_any("Qwen/Qwen2.5-VL-7B-Instruct", text, SCREEN)
    (q3,) = parse_any("Qwen/Qwen3-VL-8B-Instruct", text, SCREEN)
    assert q25.point == (960, 540)
    assert q3.point == (1855, 590)


def test_fara15_is_not_fara_7b():
    assert lookup("microsoft/Fara-7B").space == CoordinateSpace.RESIZED_PIXEL
    assert lookup("microsoft/Fara1.5-9B").space == CoordinateSpace.NORMALIZED_1000


def test_every_registry_entry_cites_a_source():
    for name, spec in known_models().items():
        assert spec.source.startswith("https://"), name
        if spec.space == CoordinateSpace.RESIZED_PIXEL:
            assert spec.resize is not None, name


def test_the_envelope_is_read_from_the_payload_not_the_model():
    # One model, three envelopes, one action.
    text = (
        '<tool_call>\n{"name": "computer_use", "arguments": '
        '{"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>'
    )
    arguments = '{"action": "left_click", "coordinate": [500, 500]}'
    as_text = parse_any("qwen/qwen3-vl-30b-instruct", text, SCREEN)
    as_content = parse_any(
        "qwen/qwen3-vl-30b-instruct",
        {"choices": [{"message": {"role": "assistant", "content": text}}]},
        SCREEN,
    )
    as_tool_call = parse_any(
        "qwen/qwen3-vl-30b-instruct",
        {"choices": [{"message": {"content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "computer_use", "arguments": arguments}}]}}]},
        SCREEN,
    )
    for (action,) in (as_text, as_content, as_tool_call):
        assert action.type is ActionType.CLICK
        assert action.point == (960, 540)
    assert as_tool_call[0].call_id == "c1"


def test_an_override_is_for_a_deployment_that_differs():
    # A server with a smaller pixel budget shows the model a smaller image.
    text = "```python\npyautogui.click(x=658, y=364)\n```"
    small = Resize(factor=28, min_pixels=3136, max_pixels=1003520)
    (default,) = parse_any("xlangai/OpenCUA-7B", text, Screen(3840, 2160))
    (overridden,) = parse_any("xlangai/OpenCUA-7B", text, Screen(3840, 2160), resize=small)
    assert default.point == (659, 365)
    assert overridden.point == (1920, 1080)


def test_a_downscaled_screenshot_is_scaled_back_for_the_hosted_apis():
    payload = {"content": [{"type": "tool_use", "id": "t", "name": "left_click",
                            "toolset_name": "computer", "input": {"coordinate": [512, 384]}}]}
    (as_sent,) = parse_any("claude-opus-5-5", payload, SCREEN)
    (scaled,) = parse_any("claude-opus-5-5", payload, SCREEN, image=Screen(1024, 576))
    assert as_sent.point == (512, 384)
    assert scaled.point == (960, 720)
    assert scaled.raw_point == (512.0, 384.0)


def test_a_payload_of_no_known_shape_says_so():
    with pytest.raises(ValueError, match="not a shape"):
        parse_any("gpt-6.1-sol", {"result": "ok"}, SCREEN)
