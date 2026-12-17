"""The README has to be right about the things it counts.

"55 tests" was written once and was wrong within a fortnight, and it was wrong
on the front page of a repository whose argument is that numbers should be
checkable. The other three repositories in this set guard their own counts; this
is that guard.

Counted by pytest itself, because that is the number a reader who runs the
suite will see. An earlier version of this guard counted ``def test_`` lines
and multiplied by the length of each ``@parametrize`` list it could read. A
list held in a variable counted as one case, so the guard agreed with a README
that said 178 while the suite ran 218.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def collected() -> int:
    listing = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         str(ROOT / "tests")],
        capture_output=True, text=True, cwd=ROOT, check=False,
    ).stdout
    found = re.search(r"(\d+) tests? collected", listing)
    assert found, listing[-500:]
    return int(found.group(1))


def test_the_readme_test_count_is_the_number_of_tests_there_actually_are():
    readme = (ROOT / "README.md").read_text()
    claims = [int(n) for n in re.findall(r"(\d+) tests", readme)]
    assert claims, "the README should say how many tests there are"
    for claim in claims:
        assert claim == collected(), (
            f"README says {claim} tests; the suite collects {collected()}"
        )


def test_the_readme_quickstart_runs_and_says_what_it_claims():
    # The first Python block in the README is the one a reader copies. It is
    # run here against whatever `polyact` is installed, so the package job in CI
    # proves the published wheel does what the front page says it does.
    readme = (ROOT / "README.md").read_text()
    block = re.search(r"```python\n(.*?)```", readme, re.DOTALL)
    assert block, "the README should open with a runnable Python example"

    scope: dict = {}
    exec(compile(block.group(1), "README.md quickstart", "exec"), scope)  # noqa: S102

    for parse, payload in (("parse_anthropic", "anthropic"), ("parse_gemini", "gemini")):
        point = scope[parse](scope[payload], scope["screen"])[0].point
        assert point == (960, 540), f"{parse} landed on {point}"


def test_every_test_file_is_where_pytest_will_find_it():
    # `testpaths = ["tests"]` with the default `test_*.py` discovery. A file
    # named otherwise is a suite nobody runs, which looks exactly like a suite
    # that passes.
    stray = [p.name for p in (ROOT / "tests").iterdir()
             if p.is_file() and p.suffix == ".py" and not p.name.startswith("test_")]
    assert stray == [], f"tests/ holds files pytest will not collect: {stray}"
