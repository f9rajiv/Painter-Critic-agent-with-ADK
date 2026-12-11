"""Unit tests for remember_next_step, the Critic's build log. No model calls."""
from types import SimpleNamespace

from agents.critic import BUILD_LOG_LENGTH, remember_next_step


def test_next_step_is_added_with_its_round():
    context = SimpleNamespace(state={"round_number": 3, "critic_feedback": {"next_step": "Add a door.", "finished": False}})
    remember_next_step(context)
    assert context.state["build_log"] == "Round 3: Add a door."


def test_log_keeps_only_the_latest_steps():
    old_log = "\n".join(f"Round {n}: step {n}" for n in range(1, BUILD_LOG_LENGTH + 1))
    context = SimpleNamespace(state={"round_number": 11, "build_log": old_log,
                                     "critic_feedback": {"next_step": "step 11", "finished": False}})
    remember_next_step(context)
    lines = context.state["build_log"].splitlines()
    assert len(lines) == BUILD_LOG_LENGTH and lines[0] == "Round 2: step 2" and lines[-1] == "Round 11: step 11"
