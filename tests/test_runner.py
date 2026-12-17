
from polyact import (
    ActionType,
    AgentRunner,
    NormalizedAction,
    TerminationReason,
    TransportError,
    TurnResult,
    Usage,
)


def action(kind=ActionType.CLICK, point=(1, 1)):
    return NormalizedAction(type=kind, provider="test", raw_name="click", point=point)


def turn(actions=(), text="", usage=None):
    return TurnResult(actions=list(actions), text=text, usage=usage)


async def test_finish_action_ends_the_run_as_completed():
    async def step(_):
        return turn([action(ActionType.FINISH)])

    result = await AgentRunner(step=step).run()
    assert result.termination_reason is TerminationReason.COMPLETED
    assert result.turns == 1


async def test_max_turns_is_reported():
    async def step(_):
        return turn([action()])

    result = await AgentRunner(step=step, max_turns=3).run()
    assert result.termination_reason is TerminationReason.MAX_TURNS
    assert result.turns == 3
    assert len(result.actions) == 3


async def test_max_tokens_is_reported():
    async def step(_):
        return turn([action()], usage=Usage(input_tokens=100, output_tokens=100, calls=1))

    result = await AgentRunner(step=step, max_turns=100, max_tokens=500).run()
    assert result.termination_reason is TerminationReason.MAX_TOKENS
    assert result.usage.total_tokens >= 500


async def test_hitting_both_budgets_reports_both():
    # Collapsing this to whichever check ran first makes budget tuning
    # guesswork, so the combined reason is its own value.
    async def step(_):
        return turn([action()], usage=Usage(input_tokens=250, output_tokens=250, calls=1))

    result = await AgentRunner(step=step, max_turns=2, max_tokens=1000).run()
    assert result.termination_reason is TerminationReason.MAX_TURNS_AND_TOKENS


async def test_a_model_that_narrates_instead_of_acting_is_caught():
    calls = {"n": 0}

    async def step(_):
        calls["n"] += 1
        return turn(text="First I would click the compose button, then I would type.")

    result = await AgentRunner(step=step, max_turns=100).run()
    assert result.termination_reason is TerminationReason.NO_TOOL_CALLS
    assert calls["n"] == 5


async def test_the_streak_resets_on_a_real_action():
    # Four silent turns then an action must not count towards the next streak.
    script = [turn(), turn(), turn(), turn(), turn([action()]), turn(), turn(), turn()]
    it = iter(script)

    async def step(_):
        return next(it)

    result = await AgentRunner(step=step, max_turns=8).run()
    assert result.termination_reason is TerminationReason.MAX_TURNS


async def test_transport_error_is_not_a_score():
    async def step(_):
        raise TransportError("502 from proxy")

    result = await AgentRunner(step=step).run()
    assert result.termination_reason is TerminationReason.TRANSPORT_ERROR
    assert result.error == "502 from proxy"
    # The whole point: this attempt produced no evidence about the model, and
    # `ok` is what stops it being averaged in as a failure.
    assert result.ok is False


async def test_a_genuine_failure_is_still_a_score():
    async def step(_):
        return turn([action()])

    result = await AgentRunner(step=step, max_turns=2).run()
    assert result.ok is True


async def test_a_driver_failure_keeps_the_trace():
    # An exception out of `execute` used to escape `run` entirely: no
    # RunResult, so no termination reason, no usage total and no partial action
    # list. The caller lost the whole trace over one failed click.
    #
    # It is also kept apart from TRANSPORT_ERROR on purpose. The provider
    # answered; the browser refused. Those point at different things to go and
    # fix, and only one of them means the attempt leaves the denominator —
    # which is why `ok` is True here and False there.
    async def step(_):
        return turn([action(point=(7, 7))])

    async def execute(_):
        raise RuntimeError("element not visible")

    result = await AgentRunner(step=step, execute=execute).run()
    assert result.termination_reason is TerminationReason.ENVIRONMENT_ERROR
    assert result.error == "RuntimeError: element not visible"
    assert result.ok is True
    assert [a.point for a in result.actions] == [(7, 7)]
    assert result.turns == 1


async def test_executed_actions_reach_the_environment_in_order():
    executed = []
    script = [turn([action(point=(1, 1))]), turn([action(point=(2, 2))]),
              turn([action(ActionType.FINISH)])]
    it = iter(script)

    async def step(_):
        return next(it)

    async def execute(a):
        executed.append(a.point)

    await AgentRunner(step=step, execute=execute).run()
    assert executed == [(1, 1), (2, 2)]


async def test_usage_accumulates_across_turns():
    script = [
        turn([action()], usage=Usage(input_tokens=10, output_tokens=5, calls=1)),
        turn([action(ActionType.FINISH)], usage=Usage(input_tokens=20, output_tokens=7, calls=1)),
    ]
    it = iter(script)

    async def step(_):
        return next(it)

    result = await AgentRunner(step=step).run()
    assert result.usage.input_tokens == 30
    assert result.usage.output_tokens == 12
    assert result.usage.calls == 2


async def test_zero_turn_budget_terminates_before_calling_the_model():
    called = {"n": 0}

    async def step(_):
        called["n"] += 1
        return turn([action()])

    result = await AgentRunner(step=step, max_turns=0).run()
    assert called["n"] == 0
    assert result.termination_reason is TerminationReason.MAX_TURNS


async def test_a_hosted_model_that_says_it_is_done_ends_as_completed():
    # The hosted APIs have no finish action. A turn with no tool call and a
    # stop reason of "done" is how they finish, and it is not narration.
    async def step(_):
        return TurnResult(text="The form is submitted.", done=True)

    result = await AgentRunner(step=step).run()
    assert result.termination_reason is TerminationReason.COMPLETED


async def test_done_does_not_cut_short_a_turn_that_still_has_actions():
    turns = iter([TurnResult(actions=[action()], done=True),
                  TurnResult(actions=[action(ActionType.FINISH)])])

    async def step(_):
        return next(turns)

    result = await AgentRunner(step=step).run()
    assert result.turns == 2
    assert len(result.actions) == 2
