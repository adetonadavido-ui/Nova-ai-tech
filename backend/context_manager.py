"""Bounded, recency-aware conversation context selection for NOVA."""
from collections.abc import Sequence


def select_recent_messages(
    messages: Sequence,
    max_messages: int = 20,
    max_chars: int = 24000,
) -> list[dict[str, str]]:
    """Keep the newest contiguous conversation suffix within a character budget.

    The caller validates per-message size. The newest user message is always
    retained; older context is dropped before newer context. This is a
    deterministic character-budget safeguard, not an exact tokenizer.
    """
    if max_messages < 1 or max_chars < 1:
        raise ValueError("Context limits must be positive.")

    selected: list[dict[str, str]] = []
    used = 0
    for message in reversed(messages):
        content = message.content.strip()
        if not content:
            continue
        cost = len(content)
        if len(selected) >= max_messages or used + cost > max_chars:
            break
        selected.append({"role": message.role, "content": content})
        used += cost

    if not any(item["role"] == "user" for item in selected):
        latest_user = next(
            (item for item in reversed(messages) if item.role == "user" and item.content.strip()),
            None,
        )
        if latest_user is not None:
            content = latest_user.content.strip()
            if len(content) > max_chars:
                raise ValueError("The latest user message exceeds the context budget.")
            selected = [{"role": "user", "content": content}]

    selected.reverse()
    return selected
