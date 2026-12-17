"""Every fixture, run through the parser a caller would actually use.

A fixture is a response copied from a model's official documentation, its
reference code, or a recorded run. Nothing under ``tests/fixtures`` is made up:
each file says where it came from and when, and this test refuses one that
does not.

``expect`` is a subset. A fixture pins the fields that matter for the case it
is there to cover and leaves the rest alone, so adding a metadata key to a
parser does not mean editing thirty files.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import polyact
from polyact import CoordinateSpace, Screen, parse_any

FIXTURES = sorted((Path(__file__).parent / "fixtures").rglob("*.json"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _run(fixture: dict):
    screen = Screen(**fixture["screen"])
    call = fixture.get("call")
    if call:
        # A response from a model the registry deliberately does not list.
        parser = getattr(polyact, call["parser"])
        return parser(fixture["payload"], screen, space=CoordinateSpace(call["space"]))
    overrides = {
        key: CoordinateSpace(value) for key, value in fixture.get("overrides", {}).items()
    }
    return parse_any(fixture["model"], fixture["payload"], screen, **overrides)


def _matches(action, expected: dict) -> list[str]:
    got = action.to_dict()
    problems = []
    for key, want in expected.items():
        if key == "metadata":
            for name, value in want.items():
                if got["metadata"].get(name) != value:
                    problems.append(f"metadata[{name!r}]: {got['metadata'].get(name)!r} != {value!r}")
        elif got[key] != want:
            problems.append(f"{key}: {got[key]!r} != {want!r}")
    return problems


def test_there_are_fixtures_to_run():
    # An empty glob passes every parametrised test below by running none.
    assert len(FIXTURES) >= 25


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_fixture(path: Path):
    fixture = _load(path)

    # Where it came from, and when. A fixture without these is an invented
    # payload with extra steps.
    assert fixture["source"].startswith("https://"), path
    assert fixture["accessed"], path
    assert fixture["kind"].strip(), path

    actions = _run(fixture)
    if fixture["expect"] is None:
        # Recorded by scripts/record_fixture.py and not yet checked by hand.
        # It parses without raising; what it should say is still to be filled in.
        return
    assert len(actions) == len(fixture["expect"]), [a.to_dict() for a in actions]
    for action, expected in zip(actions, fixture["expect"]):
        assert _matches(action, expected) == [], path
