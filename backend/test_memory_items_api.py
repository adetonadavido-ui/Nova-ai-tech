import pytest
from pydantic import ValidationError

from memory_items_api import MemoryItemCreate, MemoryItemUpdate


def test_memory_item_defaults_to_private_not_used_in_chat():
    item = MemoryItemCreate(category="project", title="NOVA", content="Building NOVA")
    assert item.use_in_chat is False


def test_memory_item_rejects_unknown_category():
    with pytest.raises(ValidationError):
        MemoryItemCreate(category="secret", title="x", content="y")


def test_memory_item_update_requires_fields_at_route_layer():
    payload = MemoryItemUpdate()
    assert payload.model_dump(exclude_unset=True) == {}


def test_memory_item_fields_are_bounded():
    with pytest.raises(ValidationError):
        MemoryItemCreate(category="goal", title="x" * 121, content="valid")
