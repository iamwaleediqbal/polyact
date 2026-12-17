"""The README has to be right about the things it counts.

"55 tests" was written once and was wrong within a fortnight, and it was wrong
on the front page of a repository whose argument is that numbers should be
checkable. The other three repositories in this set guard their own counts; this
is that guard.

Counted the way pytest counts, because that is the number a reader who runs the
suite will see: one per ``def test_``, times the cases each stacked
``@parametrize`` expands it into.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _cases(path: Path) -> int:
    tree = ast.parse(path.read_text())
    total = 0
    for node in tree.body:
        # AsyncFunctionDef too: test_runner.py is entirely async, and counting
        # only sync definitions silently valued that whole file at zero — which
        # is exactly the kind of quiet undercount this guard exists to catch.
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_"):
            continue
        factor = 1
        for mark in node.decorator_list:
            if not isinstance(mark, ast.Call):
                continue
            name = ast.unparse(mark.func)
            if "parametrize" not in name or len(mark.args) < 2:
                continue
            values = mark.args[1]
            if isinstance(values, (ast.List, ast.Tuple)):
                factor *= max(1, len(values.elts))
        total += factor
    return total


def collected() -> int:
    return sum(_cases(p) for p in sorted(ROOT.glob("tests/test_*.py")))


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
