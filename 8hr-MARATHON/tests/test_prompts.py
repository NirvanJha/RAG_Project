import pytest

from app.agents.prompts import (
    CONVERSATIONAL,
    build_context,
    format_history,
    normalize_planner_decision,
)


@pytest.mark.parametrize("raw", [
    "CONVERSATIONAL",
    "conversational",
    "'CONVERSATIONAL'",
    "CONVERSATIONAL.",
    "CONVERSATIONAL\nThe user is greeting.",
    "  `CONVERSATIONAL`  ",
])
def test_planner_conversational_variants(raw):
    assert normalize_planner_decision(raw) == CONVERSATIONAL


@pytest.mark.parametrize("raw,expected", [
    ("how to autoscale pods", "how to autoscale pods"),
    ('"kubernetes cronjob schedule syntax"', "kubernetes cronjob schedule syntax"),
    ("Search query: parallel work queue", "parallel work queue"),
    ("Refined search query: job monitoring\nbecause...", "job monitoring"),
])
def test_planner_search_queries(raw, expected):
    assert normalize_planner_decision(raw) == expected


def test_conversational_prefix_inside_word_is_not_misrouted():
    assert normalize_planner_decision("conversationalist agents in k8s") != CONVERSATIONAL


def test_format_history_excludes_latest_and_limits_window():
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(30)]
    history = format_history(msgs, max_messages=4)
    lines = history.splitlines()
    assert len(lines) == 4
    assert lines[-1].endswith("m28")      # latest (m29) excluded
    assert "m24" not in history


def test_format_history_empty():
    assert format_history([], 10) == ""
    assert format_history([{"role": "user", "content": "hi"}], 10) == ""


def test_build_context_numbers_sources_and_truncates():
    cites = [{"source": f"doc{i}.pdf", "content": "x" * 100} for i in range(10)]
    block, used = build_context(cites, max_chars=400)
    assert 1 <= len(used) < 10
    assert [c["id"] for c in used] == list(range(1, len(used) + 1))
    assert 'id="1" name="doc0.pdf"' in block
    assert block.startswith("<context>") and block.endswith("</context>")
