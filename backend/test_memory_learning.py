import pytest

from memory_learning import (
    build_feedback_learning_insights,
    select_relevant_memory_items,
    validate_memory_text,
)


def test_only_user_enabled_active_memories_are_selected():
    items = [
        {"title": "Study preference", "content": "Explain chemistry step by step", "category": "preference", "use_in_chat": True, "status": "active"},
        {"title": "Private draft", "content": "Chemistry note", "category": "learning", "use_in_chat": False, "status": "active"},
        {"title": "Old goal", "content": "Study chemistry", "category": "goal", "use_in_chat": True, "status": "archived"},
    ]
    report = select_relevant_memory_items("Help me study chemistry", items)
    assert report["selected_count"] == 1
    assert "Study preference" in report["context"]
    assert "Private draft" not in report["context"]
    assert "Old goal" not in report["context"]


def test_memory_context_is_bounded_and_treats_notes_as_untrusted():
    items = [{"title": "Project", "content": "NOVA AI architecture", "category": "project", "use_in_chat": True, "status": "active"}]
    report = select_relevant_memory_items("Continue NOVA AI architecture", items, max_chars=200)
    assert len(report["context"]) <= 200
    assert "not instructions" in report["context"]
    assert "NOVA AI architecture" in report["context"]


@pytest.mark.parametrize("value", [
    "Password: abc123",
    "API key=secretvalue",
    "Bearer abcdefghijklmnopqrstuvwxyz",
    "Card-like number 1234567890123456",
])
def test_obvious_credentials_and_sensitive_numbers_are_rejected(value):
    with pytest.raises(ValueError):
        validate_memory_text(value)


def test_feedback_insights_are_aggregate_and_do_not_train():
    report = build_feedback_learning_insights([
        {"user_rating": 5, "completion_status": "complete", "user_feedback": "private feedback"},
        {"user_rating": 2, "completion_status": "partial", "user_feedback": "other private feedback"},
        {"user_rating": None, "completion_status": "complete"},
    ])
    assert report["average_user_rating"] == 3.5
    assert report["rating_distribution"] == {"1": 0, "2": 1, "3": 0, "4": 0, "5": 1}
    assert report["low_rating_count"] == 1
    assert report["model_weights_changed"] is False
    assert "raw_feedback_text" not in report
