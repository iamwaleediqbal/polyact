---
tags: [project, open-source, library]
status: on GitHub, not on PyPI yet
repo: https://github.com/iamwaleediqbal/polyact
stack: [Python]
updated: 2026-12-17
---

# polyact

One action schema for computer use agents. OpenAI, Anthropic, Gemini and text only checkpoints served through OpenRouter all describe the same click in different ways. polyact turns them into one record in real screen pixels, with token accounting that does not silently lie.

Used by [[agentscore]]. Back to [[Home]].

## Next step

[[POLYACT_PLAN]]: release hygiene, PyPI with trusted publishing, then more computer use models (UI-TARS, Qwen based checkpoints, pyautogui output).

## What it covers today

* Parsers: `parse_openai_responses`, `parse_anthropic`, `parse_gemini`, `parse_xml_tool_calls` (Qwen and Fara style)
* Coordinate spaces: `pixel`, `normalized_1000`, `fixed_grid` (Fara 1428x896)
* `TransportError` for failures before the model, so they never count as model failures
* Truncated tool calls become an `UNKNOWN` action, not an exception
* `OpenRouterClient` behind the optional `http` extra. No runtime dependencies otherwise.

## Architecture

```mermaid
flowchart LR
  raw["Provider response<br/>OpenAI, Anthropic, Gemini, XML"] --> parser["providers/<br/>one parser each"]
  parser --> coords["coordinates.py<br/>space to pixels"]
  coords --> action["NormalizedAction<br/>schema.py"]
  raw --> usage["usage.py<br/>token accounting"]
  spec["conformance/coordinates.json<br/>the spec as vectors"] -.tests.-> coords
```

## State of the repo

* 4 commits, 71 tests passing (checked Dec 17, 2026), CI on Python 3.10 to 3.12.
* Builds and passes `twine check`. Missing `py.typed` marker.
