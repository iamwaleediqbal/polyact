"""The agent loop, with budgets that are reported rather than silently hit.

A run that stops has to say why, and the reason has to distinguish every way a
run can end, because from the outside they all look like "it stopped". The full
set is :class:`TerminationReason`:

* the model said it was finished
* it ran out of turns, or out of tokens, or out of both at once
* it stopped emitting actions and started narrating
* the provider failed — no evidence about the model at all
* the environment failed — the browser or desktop refused, not the model
* the harness failed — the caller's own step raised, not the model

The narration case matters more than it sounds. Weaker checkpoints fall into
describing what they would do instead of doing it, and without a specific
termination reason that failure is indistinguishable from a hard task. The last
three are kept apart because they point at different things to go and fix. The
provider and harness failures mean the attempt should leave the denominator;
the environment failure does not.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .schema import (
    ActionType,
    NormalizedAction,
    TerminationReason,
    TransportError,
    TurnResult,
)
from .usage import Usage

# Consecutive turns with no action before a run is abandoned. Five is not
# magic, it is the point past which a model that has started narrating has
# essentially never recovered in practice.
MAX_NO_ACTION_STREAK = 5


async def _maybe_await(value: Any) -> Any:
    """The value, awaited if it needs to be.

    ``step`` and ``execute`` are usually coroutines and do not have to be. A
    plain ``def execute(action)`` that drives a synchronous browser returns
    ``None``; awaiting that raised after the click had already happened, and
    the run was filed as an environment failure the environment never had.
    """
    return await value if inspect.isawaitable(value) else value


@dataclass
class RunResult:
    actions: list[NormalizedAction] = field(default_factory=list)
    turns: int = 0
    usage: Usage = field(default_factory=Usage)
    termination_reason: TerminationReason = TerminationReason.COMPLETED
    final_text: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Whether this run produced evidence about the model at all.

        A transport failure is not a low score, it is an absent one, and the
        difference has to survive all the way to the report. A harness failure
        is the same: the attempt stopped because the code around the model
        broke, and it says nothing about the model.
        """
        # `not in` compares with `==`, not `is`: these are str-enum members, and
        # the reason `coordinates.CoordinateSpace` gives for that rule applies.
        return self.termination_reason not in (
            TerminationReason.TRANSPORT_ERROR,
            TerminationReason.HARNESS_ERROR,
        )


@dataclass
class AgentRunner:
    """Drives one attempt.

    ``step`` is supplied by the caller: given the actions executed so far, it
    returns the next :class:`TurnResult`. Keeping the model call outside means
    the loop is testable without a network, which is most of why the tests in
    this repo run in milliseconds.
    """

    step: Callable[[list[NormalizedAction]], Awaitable[TurnResult] | TurnResult]
    execute: Callable[[NormalizedAction], Awaitable[None] | None] | None = None
    max_turns: int = 30
    max_tokens: int | None = None

    async def run(self) -> RunResult:
        result = RunResult()
        no_action_streak = 0

        while True:
            over_turns = result.turns >= self.max_turns
            over_tokens = (
                self.max_tokens is not None and result.usage.total_tokens >= self.max_tokens
            )
            if over_turns or over_tokens:
                # Reported together when both are true. Collapsing to whichever
                # was checked first makes budget tuning guesswork.
                result.termination_reason = (
                    TerminationReason.MAX_TURNS_AND_TOKENS
                    if over_turns and over_tokens
                    else TerminationReason.MAX_TURNS
                    if over_turns
                    else TerminationReason.MAX_TOKENS
                )
                return result

            try:
                turn = await _maybe_await(self.step(result.actions))
                if not isinstance(turn, TurnResult):
                    raise TypeError(f"step returned {type(turn).__name__}, not a TurnResult")
            except TransportError as exc:
                result.termination_reason = TerminationReason.TRANSPORT_ERROR
                result.error = str(exc)
                return result
            except Exception as exc:  # noqa: BLE001 - any failure in the caller's step
                # Left to propagate, this took the RunResult with it: the
                # actions already executed, the tokens already spent and the
                # turn count were gone, over a bug that had nothing to do with
                # the model. `execute` has been handled this way from the start.
                result.termination_reason = TerminationReason.HARNESS_ERROR
                result.error = f"{type(exc).__name__}: {exc}"
                return result

            result.turns += 1
            if turn.usage:
                result.usage = result.usage + turn.usage
            if turn.text:
                result.final_text = turn.text

            if turn.done and not turn.has_actions:
                # The caller read the provider's stop signal and says the model
                # is finished. Without this, a hosted model that completed its
                # task was called five more times and filed as NO_TOOL_CALLS.
                result.termination_reason = TerminationReason.COMPLETED
                return result

            if not turn.has_actions:
                no_action_streak += 1
                if no_action_streak >= MAX_NO_ACTION_STREAK:
                    result.termination_reason = TerminationReason.NO_TOOL_CALLS
                    return result
                continue

            no_action_streak = 0
            for action in turn.actions:
                result.actions.append(action)
                if action.type == ActionType.FINISH:
                    result.termination_reason = TerminationReason.COMPLETED
                    return result
                if self.execute is not None:
                    # Outside the try, an exception from the driver escaped
                    # `run` entirely: no RunResult, so no termination reason,
                    # no usage total and no partial action list — the caller
                    # lost the whole trace over one failed click.
                    try:
                        await _maybe_await(self.execute(action))
                    except Exception as exc:  # noqa: BLE001 - any driver failure
                        result.termination_reason = TerminationReason.ENVIRONMENT_ERROR
                        result.error = f"{type(exc).__name__}: {exc}"
                        return result
