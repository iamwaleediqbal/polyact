# polyact

**One action schema for computer-use agents.** OpenAI, Anthropic, Gemini and
text-only checkpoints served through OpenRouter all describe the same click
four different ways. This turns them into one record, in real screen pixels,
with token accounting that does not silently lie to you.

[![CI](https://github.com/iamwaleediqbal/polyact/actions/workflows/ci.yml/badge.svg)](https://github.com/iamwaleediqbal/polyact/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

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

---

## Why this exists

I spent three years building the evaluation platform that runs model batches
against browser and desktop environments. The single largest source of quiet,
score-corrupting bugs was not prompting or grading. It was that every provider
disagrees about what its own output means, and the disagreements do not raise.
They degrade.

Three of them, and what each one costs you if you miss it.

### 1. Coordinates are in four different spaces

| Provider | What it emits | Middle of a 1920x1080 screen |
|---|---|---|
| OpenAI Responses | screenshot pixels | `x: 960, y: 540` |
| Anthropic Messages | screenshot pixels, as an array | `coordinate: [960, 540]` |
| Gemini | 0-1000 on each axis | `x: 500, y: 500` |
| Fara-7B and similar | a fixed 1428x896 canvas | `x: 714, y: 448` |

Read a Gemini `500` as a pixel and your agent clicks the top-left corner of
every screen forever. It does not crash. It scores 0% and looks like a weak
model.

The reverse is subtler. A fixed-canvas checkpoint answers in 1428x896 whatever
you sent it, so on a 1920-wide screen its coordinates are consistently 74% of
where they should be. That produces an agent that mostly works and occasionally
clicks the wrong menu item, which is far harder to notice than one that fails
outright.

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

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/iamwaleediqbal/polyact.git
cd polyact
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

That is the whole setup. There is no key to configure and no account to
create, because the parsing and accounting this library does never calls a
model. The tests run offline in well under a second.

`OpenRouterClient` is the one part that does reach the network, and it is the
only thing in the package that needs a dependency:

```bash
pip install "polyact[http]"
```

Without that extra, importing it raises an error naming the extra rather than a
bare `No module named 'httpx'`. It reads `OPENROUTER_API_KEY` from the
environment when you use it, and nothing else in the package touches it.

Once published:

```bash
pip install polyact
```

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

Five outcomes that look identical from outside and must not be collapsed:

| Reason | Means |
|---|---|
| `COMPLETED` | the model said it was done |
| `MAX_TURNS` / `MAX_TOKENS` / `MAX_TURNS_AND_TOKENS` | it ran out of budget |
| `NO_TOOL_CALLS` | it stopped acting and started narrating |
| `TRANSPORT_ERROR` | it never reached a model |
| `ENVIRONMENT_ERROR` | the browser or desktop being driven refused |

`NO_TOOL_CALLS` earns its own value because weaker checkpoints fail by
describing what they would do instead of doing it, and without a specific
reason that is indistinguishable from a hard task.

`ENVIRONMENT_ERROR` is separate from `TRANSPORT_ERROR` because they point at
different things to go and fix: one is the provider, the other is the thing
being operated. An exception out of `execute` used to escape `run()` entirely,
so a single failed click cost the caller the whole trace — no termination
reason, no usage total, and none of the actions that had already succeeded.

Both budgets are checked together, so hitting turns and tokens at once reports
`MAX_TURNS_AND_TOKENS` rather than whichever check happened to run first.
Collapsing them makes budget tuning guesswork.

## Tests

```bash
pytest -q
```

71 tests, no network. The model call is injected into `AgentRunner` rather than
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
