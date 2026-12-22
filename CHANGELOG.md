# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-22

### Added

- `TerminationReason.HARNESS_ERROR`. An exception from `step` other than
  `TransportError` ends the run with this reason. The actions, usage and turn
  count from before the failure are kept, and `error` holds the exception type
  and message. A `step` that returns something other than a `TurnResult` ends
  the same way.

### Changed

- An exception from `step` no longer propagates out of `AgentRunner.run()`.
  Code that caught one around `run()` now reads `termination_reason` and
  `error` instead. Cancellation still propagates.
- `RunResult.ok` is `False` for `HARNESS_ERROR` as well as `TRANSPORT_ERROR`.

### Fixed

- `parse_glm` reads a repeated `<|begin_of_box|>` with no closing token in
  linear time. 80 kB took 2 seconds.
- `parse_pyautogui` reads thousands of call lines in linear time. 80 kB took
  4.5 seconds.
- `parse_json_actions` reads an unclosed code fence followed by whitespace in
  linear time. 10 kB took over a second.
- Doubled braces, `{{"action": "click"}}`, are an `UNKNOWN` action. Before,
  `parse_xml_tool_calls`, `parse_json_actions` and `parse_glm` raised
  `TypeError`.
- An integer of more than 4300 digits no longer raises. Python refuses to read
  one with a `ValueError` that is not a `JSONDecodeError`.
- `pyautogui.click(clicks=[2])` no longer raises `TypeError`.
- `NormalizedAction.to_dict()` always returns something `json.dumps` accepts.
  A set, bytes, `...` or `NaN` that the model wrote into an argument is kept as
  its repr.

## [0.1.1] - 2026-12-17

Found by testing the 0.1.0 wheel from PyPI against inputs its own suite did not
cover.

### Fixed

- `parse_json_actions` reads a JSON array, and objects separated by commas
  with no brackets, as one action each. Before, two or more actions became a
  single `UNKNOWN`.
- ShowUI: `value` is read as the text of `INPUT` and `ANSWER` and the direction
  of `SCROLL`, `ENTER` is a key press, and a `position` of two points is the
  start and end of a drag. Before, the two points were read as a box and the
  drag started at its midpoint with no end. `SELECT` is `UNKNOWN` with its
  position and value kept.
- A coordinate, scroll amount or token count of `NaN`, `Infinity` or a number
  too large for a float no longer raises. The action has no point, and
  `as_number` and `as_point` return `None`.
- Deeply nested model output, such as a bracket or an operator repeated a few
  hundred times, is an `UNKNOWN` action. Before, `parse_ui_tars`, `parse_glm`
  and `parse_cogagent` raised `MemoryError` and `parse_xml_tool_calls` raised
  `RecursionError`.
- A response body of the wrong shape, such as `"output": 1` or a candidate that
  is a number, yields no actions instead of `TypeError` or `AttributeError`.
  The same holds for `extract_usage`, which now always returns integer counts.
- `OpenRouterClient` raises `TransportError` when the response is valid JSON
  but not an object.
- `AgentRunner` accepts a plain function for `execute` and for `step`. Before,
  a plain `execute` ran the action and then ended the run as
  `ENVIRONMENT_ERROR`.
- `extract_usage` adds Gemini's `toolUsePromptTokenCount` to `input_tokens`.
- Parsing model text no longer emits Python `SyntaxWarning`s.
- `parse_ui_tars`, `parse_glm` and `parse_cogagent` read a long repeated
  response in linear time. Three patterns took seconds on 40 kB of repeated
  text.
- The README said 178 tests while the suite ran 218. The guard now asks pytest
  for the count. It is 277.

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

[Unreleased]: https://github.com/iamwaleediqbal/polyact/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/iamwaleediqbal/polyact/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/iamwaleediqbal/polyact/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/iamwaleediqbal/polyact/releases/tag/v0.1.0
