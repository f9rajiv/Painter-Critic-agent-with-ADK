"""Unit tests for the Critic's stop rule. No model calls."""
from types import SimpleNamespace

from agents.critic import stop_when_finished


def make_context(state: dict) -> SimpleNamespace:
    return SimpleNamespace(state=state, actions=SimpleNamespace(escalate=False))


def test_finished_feedback_stops_the_loop():
    context = make_context({"critic_feedback": {"finished": True}})
    stop_when_finished(context)
    assert context.actions.escalate is True


def test_unfinished_or_missing_feedback_does_not_stop():
    for state in ({"critic_feedback": {"finished": False}}, {}):
        context = make_context(state)
        stop_when_finished(context)
        assert context.actions.escalate is False
