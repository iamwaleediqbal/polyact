# polyact: release and expansion plan

For the coding model working in this repo. Read the whole file before starting.

Phases 1 and 2 ship together as a single first release, 0.1.0. An earlier version of this plan released Phase 1 as 0.1.0 and Phase 2 as 0.2.0. Nothing was published in between, so there is one release and one STOP before it.

## Ground rules

1. Never run `git push`, push a tag, or publish to PyPI or TestPyPI. Waleed runs every git and publish command himself. At each STOP point, stop and print the exact commands for him.
2. No new runtime dependencies. Parsers, coordinate conversion and token accounting stay pure Python and offline.
3. `conformance/coordinates.json` is the spec. Every new coordinate rule goes in through `conformance/generate.py`, with both `exact` and `pixels` values, and `tests/test_conformance.py` must pass against the committed file.
4. Never invent a model payload. Every fixture comes from a real recorded response or from the model's official docs or reference inference code, and each fixture file states its source and date.
5. Keep the README voice: plain, specific, one claim per sentence, every number checkable. No marketing words.
6. Never mention any employer, client or internal platform in code, docs or commit messages.
7. Every phase ends green: `ruff check .`, `pytest -q`, `python -m build` and `twine check dist/*` all pass.

## Current state (checked Dec 17, 2026)

* Phases 1 and 2 are done and sit uncommitted in the working tree.
* Version 0.1.0. 218 tests pass in about 0.2 seconds. Ruff is clean. CI is set up for Python 3.10, 3.11, 3.12 and 3.13, and the workflows have not run yet.
* `python -m build` succeeds and `twine check` passes for both the wheel and the sdist. The wheel was installed and tested on Python 3.10 and 3.13.
* Not on PyPI yet (the name `polyact` is free). No git tags.
* Parsers: OpenAI Responses, Anthropic, Gemini, Chat Completions, XML tool calls, UI-TARS, pyautogui, GLM, CogAgent, JSON actions.
* Coordinate spaces: `pixel`, `normalized_1000`, `normalized_999`, `normalized_1`, `resized_pixel`, `fixed_grid`.
* Every fixture is an example from official documentation or reference code. None is a live recording yet.

## Phase 1: release hygiene (about half a day)

1. Add `src/polyact/py.typed` and confirm the wheel contains it.
2. Single version source. Use `[tool.hatch.version] path = "src/polyact/__init__.py"` and `dynamic = ["version"]` in `pyproject.toml`. Add a test that the installed package version equals `polyact.__version__`.
3. Silence the pytest-asyncio deprecation warning with `asyncio_default_fixture_loop_scope = "function"`.
4. CI:
   * Add Python 3.13 to the matrix and to the classifiers.
   * Add a `package` job: build the sdist and wheel, run `twine check`, install the wheel (not editable) into a clean venv, and run `tests/test_readme.py` against it, so the artifact that gets published is the one that gets tested.
5. README:
   * Put `pip install polyact` near the top. Move the from source block under a Development heading.
   * Replace any relative link with a full GitHub URL, because PyPI renders the README outside the repo.
   * Add a short Supported models table: provider or model family, payload shape, coordinate space, parser function.
6. Add `CHANGELOG.md` in Keep a Changelog format with one 0.1.0 entry that covers both phases.
7. Add `.github/workflows/release.yml`:
   * Trigger on a pushed tag matching `v*`, plus `workflow_dispatch` with a choice input `target: testpypi | pypi`.
   * Steps: checkout, build, `twine check`, then `pypa/gh-action-pypi-publish` using PyPI Trusted Publishing (`permissions: id-token: write`, job `environment: pypi` or `testpypi`). No API token anywhere in the repo.
   * Fail the release if the tag version does not match `polyact.__version__`.
8. Add a short `CONTRIBUTING.md` with the recipe for adding a model (the Phase 2 steps 1, 3, 5 and 6 in order).

Phase 1 has no release of its own. Go straight on to Phase 2.

## Phase 2: any computer use model (about 2 to 3 days)

Goal: read the action from every widely used computer use model correctly, including open checkpoints.

1. **Research before code.** Write `docs/MODEL_CONVENTIONS.md` first. For each model family, record from its official model card or reference inference code: the output format, the coordinate space, any image resize applied before the model sees the screenshot, and the source link. Mark anything you could not confirm as unverified and do not implement it. Candidates to check:
   * Qwen2.5-VL based checkpoints (UI-TARS-1.5, Holo1, OpenCUA and similar). Believed to emit absolute pixels on the resized image, after a smart resize to multiples of 28 within a min and max pixel budget. Verify per model.
   * Qwen3-VL. Believed to use 0 to 1000 relative coordinates, which `normalized_1000` already covers. Verify.
   * UI-TARS action strings, for example `click(start_box='(x,y)')`, and any newer point tag format.
   * pyautogui code output, for example `pyautogui.click(x=..., y=...)`, used by OpenCUA and several OSWorld baselines.
   * Models that answer with a bounding box instead of a point (for example GLM-4.5V style boxes).
2. **New coordinate space `resized_pixel`.** Add a `Resize` spec (factor, min_pixels, max_pixels) and a `smart_resize` function that matches the reference implementation exactly, rounding included. Conformance cases must cover odd screen sizes, screens below `min_pixels`, screens above `max_pixels`, and values that round at .5.
3. **New parsers.** Pure, offline, one module each:
   * `parse_ui_tars(text, screen, space=...)`: both action string formats, thought text before the action, and several actions in one turn.
   * `parse_pyautogui(code, screen, space=...)`: parse with the `ast` module only, never `eval` or `exec`. Support click, doubleClick, rightClick, moveTo, dragTo, scroll, write, typewrite, press and hotkey. Anything else becomes `UNKNOWN` with the reason.
   * Box handling: a box `[x1, y1, x2, y2]` becomes its center point, and the raw box is kept on the action.
4. **Model registry.** A `polyact.models` module mapping known model ids (OpenRouter and Hugging Face names) to parser, coordinate space and resize. `parse_any(model_id, payload, screen)` picks the right one and raises a clear error for an unknown id instead of guessing.
5. **Fixtures.** Put real responses in `tests/fixtures/<model>/`. Add `scripts/record_fixture.py`, which uses `OpenRouterClient` to send one screenshot and a fixed instruction to a model and saves the raw response with its metadata (model id, date, screen size, resize). Waleed runs it with his own key. The coding model never calls a paid API.
6. **Bad output.** Every new parser returns `UNKNOWN` with the parse error for truncated or garbled output, the same way the XML parser does, and never raises for a model mistake. `TransportError` stays for transport failures only.
7. Update the README Supported models table, `conformance/README.md` and the changelog. The version stays 0.1.0.

**STOP.** When both phases are green, print the release commands below for Waleed and stop.

## Waleed's one time PyPI setup (browser, about 10 minutes)

1. Create accounts on pypi.org and test.pypi.org and turn on two factor authentication on both.
2. On each site, open Account settings, then Publishing (pypi.org/manage/account/publishing), and add a pending publisher:
   * PyPI project name: `polyact`
   * Owner: `iamwaleediqbal`
   * Repository: `polyact`
   * Workflow: `release.yml`
   * Environment: `pypi` on PyPI, `testpypi` on TestPyPI
3. On GitHub, in the repo: Settings, Environments, create `pypi` and `testpypi`. Optionally require yourself as a reviewer on `pypi`, so nothing publishes without your click.

## Release commands (Waleed runs these)

```
git checkout -b release-0.1.0
git add -A
git commit -m "Prepare 0.1.0 release"
git push -u origin release-0.1.0
```

Open a pull request on GitHub, wait for CI to pass, merge it. Then:

```
git checkout main
git pull
```

Dry run: on GitHub, Actions, release, Run workflow, target `testpypi`. Then check it installs:

```
python3 -m venv /tmp/try && /tmp/try/bin/pip install -i https://test.pypi.org/simple/ polyact
```

Real release:

```
git tag v0.1.0
git push origin v0.1.0
```

Check: `pip install polyact` in a fresh venv and run the README quickstart.

## Phase 3: launch (1 day, after 0.1.0 is live)

1. Show HN: "Show HN: polyact, one action schema for computer use agents". The Gemini 500 example in three lines, the coordinate spaces table, the truncated tool call point, the install line, the link. No adjectives. Waleed posts it.
2. A post in r/LocalLLaMA about the resized pixel problem with open checkpoints, since that is the one people running UI-TARS and Qwen based models hit.
3. Link polyact from the agentscore README and the portfolio site.
4. If you find an open source agent project that converts Gemini or Qwen coordinates wrongly, open one helpful issue or PR that points to the conformance vectors. Only where it genuinely helps.

## Phase 4: after launch

* Answer issues within a day during the first month.
* A request for a new model becomes a Phase 2 style addition: research note, conformance cases, fixture, parser, release.
* Record live fixtures for the main model families with `scripts/record_fixture.py`. Go to 1.0.0 once those exist and the schema has held through a release or two without a breaking change.
* The README ends with one line saying how to reach Waleed for help adding polyact to an agent.

## Definition of done

* `pip install polyact` works on Python 3.10 to 3.13 with no extra dependencies.
* `parse_any` covers OpenAI, Anthropic, Gemini, Qwen3-VL, at least one Qwen2.5-VL based checkpoint, UI-TARS and pyautogui output, each with a real fixture.
* The conformance vectors include the `resized_pixel` space.
* A release happens by pushing a tag, with no tokens stored in the repo.

## First message to paste into the code session

```
Read POLYACT_PLAN.md in this repo. Do Phase 1 and Phase 2 and follow the ground rules. When both are green, stop and give me the exact release commands from STOP.
```
