"""Unit tests for folder_name_part, the run folder naming. No model calls."""
from main import folder_name_part


def test_subject_becomes_a_safe_name():
    assert folder_name_part("A man skiing!") == "a-man-skiing"


def test_long_or_empty_subjects():
    assert len(folder_name_part("a very long subject " * 10)) <= 50
    assert folder_name_part("???") == "untitled"
