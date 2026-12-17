# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-17

First release.

### Added

- `NormalizedAction`, one record for an action from any supported model, with
  `point` in real screen pixels and `raw_point` and `space` kept beside it.
- `parse_any(model_id, payload, screen)` and the registry in `polyact.models`.
  It reads the envelope from the payload and the convention from the model id.
  An id that is not registered raises `UnknownModelError`.
- Parsers for the hosted APIs: `parse_openai_responses`, `parse_anthropic`,
  `parse_gemini` and `parse_chat_completions`.
  - `parse_openai_responses` reads the batched `actions` array of the current
    computer tool and the single `action` of the preview tool.
  - `parse_anthropic` reads `computer_toolset_20260801`, where the action is
    the block's `name`, and the earlier tool versions that use `input.action`.
    A block from another toolset is `UNKNOWN` and has no point.
  - `parse_gemini` reads `functionCall` parts and Interactions `steps`, with
    and without the `_at` suffix on action names.
- Parsers for text output: `parse_xml_tool_calls`, `parse_ui_tars`,
  `parse_pyautogui`, `parse_glm`, `parse_cogagent` and `parse_json_actions`.
  - `parse_xml_tool_calls` reads the action inside `computer_use` and
    `mobile_use` calls, falls back to a Python literal when a block is not
    JSON, and reads the `<function=…><parameter=…>` form.
  - `parse_pyautogui` reads code with `ast` and never runs it.
- Truncated or garbled output from a model is an `UNKNOWN` action carrying the
  parse error. No parser raises for it.
- Coordinate spaces `pixel`, `normalized_1000`, `normalized_999`,
  `normalized_1`, `resized_pixel` and `fixed_grid`, with `to_pixels` and
  `from_pixels`.
- `smart_resize` and `Resize`, matching the Qwen reference implementation,
  rounding included.
- `FixedGrid`, which refuses a canvas that is not aligned to the patch size.
  `FARA_GRID` is what Fara-7B's default 1440x900 viewport resizes to. Fara-7B
  itself is registered as `resized_pixel`, because its reference agent resizes
  whatever viewport it is given.
- Box output: `[x1, y1, x2, y2]` becomes its centre point, with the box kept in
  `metadata["raw_box"]`.
- `image=` on `parse_openai_responses` and `parse_anthropic`, for a screenshot
  that was downscaled before it was sent.
- `scroll` is positive down and positive right for every parser, and
  `metadata["scroll_unit"]` says whether the amount is pixels, clicks or only a
  direction.
- `as_point` and `as_number`, which read a coordinate field carrying exactly
  two numbers however it is punctuated and refuse anything ambiguous.
- `Usage`, `Pricing` and `extract_usage`. `input_tokens` is always inclusive of
  cache reads and cache writes, whichever convention the provider reports in.
- `AgentRunner` and `RunResult`, with a `TerminationReason` that separates
  completion, each budget, narration, transport failure and environment
  failure. `TurnResult.done` lets a hosted model that stops without a tool
  call end the run as `COMPLETED`.
- `OpenRouterClient` behind the `polyact[http]` extra. `FREE_ONLY` is a price
  ceiling of zero that the provider enforces.
- `conformance/coordinates.json`, the coordinate rules and `smart_resize` as
  test vectors.
- `docs/MODEL_CONVENTIONS.md`, with the source for every convention.
- Fixtures under `tests/fixtures/`, each from official documentation or
  reference code, with its source and date. `scripts/record_fixture.py`
  records one real response as a fixture.
- `py.typed`, so type checkers read the package's annotations.

[Unreleased]: https://github.com/iamwaleediqbal/polyact/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/iamwaleediqbal/polyact/releases/tag/v0.1.0
