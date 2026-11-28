import hashlib

import pytest

from graph_api import evidence_digest, normalize_entity_name


def test_entity_names_are_normalized_without_guessing_identity():
    assert normalize_entity_name("  Ada   Lovelace ") == "Ada Lovelace"


@pytest.mark.parametrize("value", ["", "  ", "x" * 161])
def test_invalid_entity_names_are_rejected(value):
    with pytest.raises(ValueError):
        normalize_entity_name(value)


def test_evidence_digest_is_deterministic_and_source_bound():
    first = evidence_digest("Book, chapter 2", "The text explicitly says X.")
    second = evidence_digest("Book, chapter 2", "The text explicitly says X.")
    other_source = evidence_digest("Different source", "The text explicitly says X.")
    assert first == second
    assert first != other_source
    assert first == hashlib.sha256(b"Book, chapter 2\\nThe text explicitly says X.").hexdigest()
