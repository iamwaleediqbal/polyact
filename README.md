# polyact

**One action schema for computer-use agents.** OpenAI, Anthropic, Gemini,
Qwen, UI-TARS and the checkpoints that answer in pyautogui code all describe
the same click differently. This turns them into one record, in real screen
pixels, with token accounting that does not silently lie to you.

[![CI](https://github.com/iamwaleediqbal/polyact/actions/workflows/ci.yml/badge.svg)](https://github.com/iamwaleediqbal/polyact/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

```bash
pip install polyact
```

```python
from polyact import Screen, parse_anthropic, parse_gemini

screen = Screen(1920, 1080)

anthropic = {"content": [{"type": "tool_use", "id": "t1", "name": "computer",
                          "input": {"action": "left_click", "coordinate": [960, 540]}}]}
gemini = {"candidates": [{"content": {"parts": [{"functionCall": {
             "name": "click_at", "args": {"x": 500, "y": 500}}}]}}]}

parse_anthropic(anthropic, screen)[0].point   # (960, 540)
parse_gemini(gemini, screen)[0].point         # (960, 540)
```

Those two responses do not contain the same numbers. Anthropic sent
`coordinate: [960, 540]`. Gemini sent `{"x": 500, "y": 500}`. Both mean the
middle of the screen and only one of them says so.

Copy that block into a file and run it — nothing above needs a key, an account
or a network connection.

When the model is known by id, one call picks the parser and the coordinate
convention:

```python
from polyact import Screen, parse_any

parse_any("ByteDance-Seed/UI-TARS-1.5-7B",
          "Thought: open it\nAction: click(start_box='(966,546)')",
          Screen(1920, 1080))[0].point        # (960, 540)
```

An id that is not in the registry raises `UnknownModelError`. It is not guessed.

---

## Why this exists

I spent three years building the evaluation platform that runs model batches
against browser and desktop environments. The single largest source of quiet,
score-corrupting bugs was not prompting or grading. It was that every provider
disagrees about what its own output means, and the disagreements do not raise.
They degrade.

Three of them, and what each one costs you if you miss it.

### 1. Coordinates are in six different spaces

| Provider | What it emits | Middle of a 1920x1080 screen |
|---|---|---|
| OpenAI Responses | screenshot pixels | `x: 960, y: 540` |
| Anthropic Messages | screenshot pixels, as an array | `coordinate: [960, 540]` |
| Gemini, Qwen3-VL, UI-TARS 1.0 | 0-1000 on each axis | `x: 500, y: 500` |
| MAI-UI | 0-999 on each axis | `[500, 500]` is one pixel past the middle |
| Aguvis, ShowUI | a 0-1 fraction of each axis | `x=0.5, y=0.5` |
| Qwen2.5-VL, UI-TARS-1.5, OpenCUA, Fara-7B | pixels of the resized image, 1932x1092 here | `(966, 546)` |
| any model sent a downscaled screenshot | pixels of that image, 1428x896 for example | `x: 714, y: 448` |

Read a Gemini `500` as a pixel and your agent clicks the top-left corner of
every screen forever. It does not crash. It scores 0% and looks like a weak
model.

The reverse is subtler. A Qwen2.5-VL based checkpoint answers in pixels of the
image its processor produced, which is the screenshot with each side moved to a
multiple of 28. A 1920x1080 screenshot becomes 1932x1092, so reading the answer
as screen pixels is wrong by 0.6% horizontally and 1.1% vertically: up to 12
pixels at the far edge. On a 7680x4320 screenshot the image is scaled down to
4760x2688 and the same mistake puts every click at 62% of where it should be.
The first produces an agent that mostly works and occasionally clicks the wrong
menu item, which is far harder to notice than one that fails outright.

`smart_resize` is the rule that produces that image, transcribed from the
reference implementation with its rounding. The pixel budget belongs to the
checkpoint: the same 3840x2160 screenshot is a 3836x2156 image for Qwen2.5-VL
and a 1316x728 image for Holo1.

```python
from polyact import smart_resize

smart_resize(1080, 1920)                        # (1092, 1932)  height, width
smart_resize(900, 1440)                         # (896, 1428)
```

`polyact` converts on the way in, and records both the raw value and the space
it came from so the trace stays auditable:

```python
action.raw_point   # (500.0, 500.0)  what the model actually said
action.space       # CoordinateSpace.NORMALIZED_1000
action.point       # (960, 540)      where that lands on this screen
```

It also refuses to construct a fixed grid that is not aligned to the vision
transformer's patch size, because an unaligned grid means the model was trained
on padded input and its edge coordinates drift:

```python
FixedGrid(width=1000, height=800, patch=28)
# ValueError: grid 1000x800 is not patch-aligned to 28 (35.71 x 28.57 patches)
```

### 2. Token counts do not mean the same thing

This one costs money rather than accuracy.

* OpenAI's `prompt_tokens` **includes** the cached tokens.
* Anthropic's `input_tokens` **excludes** both `cache_read_input_tokens` and
  `cache_creation_input_tokens`.
* Gemini reports `thoughtsTokenCount` outside the candidate count, but bills it
  at the output rate.

Add the cache column on OpenAI and you double count. Fail to add it on
Anthropic and you under-report by however much your cache hit rate is, which on
a long agent run is most of the bill. `polyact` normalises to one convention
where `input_tokens` is always fully inclusive, and there is a test asserting
that identical real work reported in opposite conventions comes out equal:

```python
openai.uncached_input_tokens == anthropic.uncached_input_tokens == 2_000
```

### 3. A broken proxy is not a bad model

If the request never reached a model, that attempt is not evidence. It is an
absent measurement, and averaging it in as a failure biases every number you
compute afterwards.

`TransportError` is raised for anything that stops a request reaching a model
or stops a response being parsed. Everything the model itself did wrong comes
back as an ordinary result you can score. `RunResult.ok` is the flag that keeps
the two apart all the way to the report.

The same principle runs the other way. A checkpoint that hits its output cap
mid-tool-call emits truncated JSON:

```
<tool_call>{"name": "click", "arguments": {"x": 500, "y":
```

That is a **model** failure and it belongs in the trace as one. Parsers that
raise on it get the harness to log it as infrastructure, which quietly removes
the attempt from that model's score and makes weak checkpoints look better than
they are. `polyact` records it as an `UNKNOWN` action carrying the parse error.

The block-matching pattern therefore treats the closing tag as optional, which
is not a detail: a pattern that requires `</tool_call>` matches nothing at all
on a genuinely truncated block, returns an empty list, and the turn reads as
narration. After a few of those the run terminates as `NO_TOOL_CALLS` — the
wrong diagnosis, produced by the module whose entire job is getting the
diagnosis right.

---

## The rules are published as vectors, not as prose

A second implementation is where a coordinate library finds out whether it is a
specification or a habit. [agentscore](https://github.com/iamwaleediqbal/agentscore)
drives a real browser in TypeScript and has to read the same numbers the same
way — and a comment in that repository saying it "mirrors polyact" would be a
claim nobody could check, guarding a failure that is silent by construction.
Read a 0-1000 answer as pixels and every click lands in the top-left quarter of
the screen; nothing raises, no request fails, and the trace records a model that
appears unable to see.

So the rules ship as test vectors:

```
conformance/coordinates.json     the spec — spaces, provider declarations, cases
conformance/generate.py          regenerates it from this library
conformance/README.md            how to consume the vectors from another language
tests/test_conformance.py        this library asserting against it
```

Each case carries `exact` — the conversion before rounding — separately from
`pixels`, which is this library's own contract on top of it: round, then clamp
into the screen. A consumer that keeps sub-pixel positions because it hands them
to a browser is still conformant as long as it agrees before rounding, and says
which one it is holding to. The shared thing is the arithmetic; the rounding is
a local decision.

The file is committed rather than built during the test run. A spec that
regenerates itself from the implementation it constrains proves only that the
code equals itself.

## Install

Python 3.10 to 3.13.

```bash
pip install polyact
```

That installs no dependencies. There is no key to configure and no account to
create, because the parsing and accounting this library does never calls a
model.

`OpenRouterClient` is the one part that does reach the network, and it is the
only thing in the package that needs a dependency:

```bash
pip install "polyact[http]"
```

Without that extra, importing it raises an error naming the extra rather than a
bare `No module named 'httpx'`. It reads `OPENROUTER_API_KEY` from the
environment when you use it, and nothing else in the package touches it.

## Supported models

`parse_any(model_id, payload, screen)` covers every row. The payload can be the
API's response body or the model's text; the envelope is read from its shape
and the convention from the model id.

| Model family | What it writes | Coordinate space | Parser |
|---|---|---|---|
| OpenAI computer use | Responses API `computer_call` items, one action or a batch | `pixel` | `parse_openai_responses` |
| Anthropic computer use | Messages API `tool_use` blocks, toolset or single tool | `pixel` | `parse_anthropic` |
| Gemini computer use | `functionCall` parts or Interactions `function_call` steps | `normalized_1000` | `parse_gemini` |
| Any model behind Chat Completions | `tool_calls`, or text in `content` | the model's own | `parse_chat_completions` |
| Qwen2.5-VL, Jedi | `<tool_call>` JSON in the text | `resized_pixel` | `parse_xml_tool_calls` |
| Qwen3-VL, Fara1.5, GUI-Owl 1.5 | `<tool_call>` JSON in the text | `normalized_1000` | `parse_xml_tool_calls` |
| Fara-7B | `<tool_call>` JSON in the text | `resized_pixel` | `parse_xml_tool_calls` |
| MAI-UI | `<tool_call>` JSON in the text | `normalized_999` | `parse_xml_tool_calls` |
| UI-TARS 1.0 | `Action: click(start_box='(x,y)')` | `normalized_1000` | `parse_ui_tars` |
| UI-TARS-1.5 | `Action: click(start_box='(x,y)')` | `resized_pixel` | `parse_ui_tars` |
| OpenCUA | pyautogui code | `resized_pixel` | `parse_pyautogui` |
| Aguvis | pyautogui code | `normalized_1` | `parse_pyautogui` |
| Holo1, Holo1.5 | `Click(x, y)` or a JSON action | `resized_pixel` | `parse_json_actions` |
| Holo2 | a JSON action | `normalized_1000` | `parse_json_actions` |
| ShowUI | a Python dict | `normalized_1` | `parse_json_actions` |
| GLM-4.1V, GLM-4.5V | `Action:` with a point or a `box_2d` | `normalized_1000` | `parse_glm` |
| CogAgent-9B | `Grounded Operation: CLICK(box=[[...]])` | `normalized_1000` | `parse_cogagent` |

Every text parser takes the space as an argument, so a checkpoint that writes
the same format in a different space is a different call rather than a
different parser. A box becomes its centre point, and the box stays on the
action in `metadata["raw_box"]`.

`parse_pyautogui` reads the code with `ast`. It does not run it. A loop, a
variable or a call it does not know comes back as an `UNKNOWN` action with the
reason.

OpenAI and Anthropic both tell callers to downscale large screenshots, and the
answer is then in pixels of the smaller image. Pass its size and the parser
scales back:

```python
parse_anthropic(response, Screen(1920, 1080), image=Screen(1024, 576))
```

[docs/MODEL_CONVENTIONS.md](https://github.com/iamwaleediqbal/polyact/blob/main/docs/MODEL_CONVENTIONS.md)
lists every model that was checked, the source for each convention, and the
ones that are not supported because their convention could not be confirmed.
[CONTRIBUTING.md](https://github.com/iamwaleediqbal/polyact/blob/main/CONTRIBUTING.md)
has the steps for adding one.

## The schema

```python
@dataclass
class NormalizedAction:
    type: ActionType                    # CLICK, TYPE, KEY, SCROLL, DRAG, FINISH, ...
    provider: str
    raw_name: str                       # what the provider called it
    call_id: str | None                 # echoed back or the next request 400s
    point: tuple[int, int] | None       # real screen pixels
    end_point: tuple[int, int] | None   # drags
    raw_point: tuple[float, float] | None
    space: CoordinateSpace
    text: str | None
    keys: tuple[str, ...]
    scroll: tuple[int, int] | None
    metadata: dict[str, Any]
```

One rule keeps it honest: **only fields every provider can populate get a named
slot.** Everything provider-specific goes in `metadata`.

That is not a style preference. A named field that only two of five providers
fill reads as universal to everything downstream, and the three that leave it
`None` become silent special cases in code that has no idea a special case
exists. `metadata` is deliberately less pleasant to reach for, so reaching for
it is a decision someone made rather than a default someone inherited.

## The run loop

```python
from polyact import AgentRunner

result = await AgentRunner(step=my_model_call, execute=my_browser, max_turns=30).run()

result.termination_reason   # why it stopped
result.usage.total_tokens
result.ok                   # False only if this attempt produced no evidence
```

Six outcomes that look identical from outside and must not be collapsed:

| Reason | Means |
|---|---|
| `COMPLETED` | the model said it was done |
| `MAX_TURNS` / `MAX_TOKENS` / `MAX_TURNS_AND_TOKENS` | it ran out of budget |
| `NO_TOOL_CALLS` | it stopped acting and started narrating |
| `TRANSPORT_ERROR` | it never reached a model |
| `ENVIRONMENT_ERROR` | the browser or desktop being driven refused |
| `HARNESS_ERROR` | the caller's own `step` raised something other than a transport failure |

`NO_TOOL_CALLS` earns its own value because weaker checkpoints fail by
describing what they would do instead of doing it, and without a specific
reason that is indistinguishable from a hard task.

`ENVIRONMENT_ERROR` is separate from `TRANSPORT_ERROR` because they point at
different things to go and fix: one is the provider, the other is the thing
being operated. An exception out of `execute` used to escape `run()` entirely,
so a single failed click cost the caller the whole trace — no termination
reason, no usage total, and none of the actions that had already succeeded.

`HARNESS_ERROR` is for a bug in the code around the model: a `KeyError` on a
response field, a parser called with the wrong arguments, a `step` that returns
something that is not a `TurnResult`. The run ends, `error` holds the exception
type and message, and the actions, usage and turn count from before the failure
are kept. `ok` is `False` for it and for `TRANSPORT_ERROR`, because neither
attempt says anything about the model. Cancelling the task is not caught.

Both budgets are checked together, so hitting turns and tokens at once reports
`MAX_TURNS_AND_TOKENS` rather than whichever check happened to run first.
Collapsing them makes budget tuning guesswork.

## Development

```bash
git clone https://github.com/iamwaleediqbal/polyact.git
cd polyact
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

296 tests, no network. The model call is injected into `AgentRunner` rather than
made inside it, which is most of why the suite runs in milliseconds and why the
budget and termination logic is testable at all.

The tests worth reading first, because they encode the bugs rather than the
happy path:

* `test_all_four_providers_agree_on_the_same_intent`
* `test_the_two_providers_agree_after_normalisation`
* `test_normalized_far_edge_stays_inside_the_screen`
* `test_truncated_xml_block_is_a_model_failure_not_an_exception`
* `test_transport_error_is_not_a_score`
* `test_a_driver_failure_keeps_the_trace`
* `test_a_cache_write_is_billed_once_not_twice`
* `test_a_point_missing_its_y_is_not_an_exception`
* `test_every_published_vector_still_holds`

## What this is not

It is not an agent framework. There is no prompt template, no memory, no
planner and no opinion about how you drive a browser. It is the layer under
all of that, and it stays small on purpose.

## License

MIT
