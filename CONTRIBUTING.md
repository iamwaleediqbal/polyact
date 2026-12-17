# Contributing

## Setup

```bash
git clone https://github.com/iamwaleediqbal/polyact.git
cd polyact
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Before opening a pull request, all four of these pass:

```bash
ruff check .
pytest -q
python -m build
twine check dist/*
```

`build` and `twine` are not in the `dev` extra. Install them with
`pip install build twine`.

## Rules that do not bend

- No runtime dependencies. Parsers, coordinate conversion and token accounting
  are pure Python and run offline.
- A parser never raises for something the model got wrong. Truncated or garbled
  output becomes an `UNKNOWN` action carrying the parse error. `TransportError`
  is for transport failures only.
- No invented payloads. Every fixture is a real recorded response, or is taken
  from the model's official documentation or reference inference code.
- `conformance/coordinates.json` is the specification. A coordinate rule that
  is not in it is not a rule.

## Adding a model

Four steps, in this order.

### 1. Write down the convention before writing code

Add the model family to `docs/MODEL_CONVENTIONS.md`. From its official model
card or reference inference code, record:

- the output format
- the coordinate space
- any resize applied to the screenshot before the model sees it
- the link each of those came from

Mark anything you could not confirm as unverified. An unverified convention is
not implemented. A guess here produces an agent that clicks slightly off and
raises nothing, which is the failure this library exists to prevent.

If the model answers in a coordinate space the library does not have, add the
space through `conformance/generate.py` first, with both `exact` and `pixels`
values for each case, regenerate `conformance/coordinates.json`, and read the
diff. `tests/test_conformance.py` must pass against the committed file.

### 2. Write the parser

One module in `src/polyact/providers/`, pure and offline. It takes the raw
response and a `Screen` and returns a list of `NormalizedAction`. If an existing
parser already reads the format and only the coordinate space differs, pass the
space as an argument instead of writing a second parser.

Fields every provider can fill go in the named slots. Everything else goes in
`metadata`. Keep `raw_point` and `space` on the action so the trace shows what
the model sent and how it was read.

### 3. Add fixtures

Put real responses in `tests/fixtures/<model>/`. Each fixture file states where
it came from and the date: the model id, the screen size sent, and either the
recording date or the documentation link it was copied from.
`tests/test_fixtures.py` runs every file in that folder and fails one that has
no `source`, `kind` or `accessed`.

`scripts/record_fixture.py` records a response through OpenRouter with your own
key. It writes `"expect": null`; fill that in by checking the answer against
the screenshot, not by copying what the parser printed.

### 4. Test the bad output

Feed the parser truncated output and garbled output. Each returns an `UNKNOWN`
action with the parse error in `metadata`, and nothing raises. A half-formed
point, one coordinate without the other, gives an action with `point` of `None`.

## After the parser

Add the model id to `src/polyact/models.py` with the link its convention came
from. `ModelSpec` refuses an entry without one.

Add the model to the Supported models table in `README.md`, add a line to
`CHANGELOG.md` under Unreleased, and update the test count in the README.
`tests/test_readme.py` fails if that count is wrong.
