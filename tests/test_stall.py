"""Unit tests for check_for_stall, the unchanged-canvas detector. No model calls."""
from types import SimpleNamespace

from agents.painter import STALL_NOTE, check_for_stall
from agents.shared import shared_canvas


def test_first_round_has_no_note():
    shared_canvas.reset()
    context = SimpleNamespace(state={})
    check_for_stall(context)
    assert context.state["stall_note"] == ""


def test_unchanged_canvas_gives_the_note():
    shared_canvas.reset()
    context = SimpleNamespace(state={})
    check_for_stall(context)
    check_for_stall(context)
    assert context.state["stall_note"] == STALL_NOTE


def test_changed_canvas_clears_the_note():
    shared_canvas.reset()
    context = SimpleNamespace(state={})
    check_for_stall(context)
    check_for_stall(context)
    shared_canvas.draw_rectangle(10, 10, 20, 20, "red")
    check_for_stall(context)
    assert context.state["stall_note"] == ""
