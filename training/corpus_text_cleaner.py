"""Conservative removal and auditing of NOVA corpus administration labels.

Explicit metadata lines, leading YAML frontmatter, and trailing administrative
sections are removed from generated training copies. Original source files are never modified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ADMIN_LINE = re.compile(
    r"^\s*(?:\*\*)?(?:domain|dataset\s*id|review\s*status|document\s*id|"
    r"reviewer|reviewed\s*at|review\s*notes|human\s*reviewed|"
    r"source|license|licence|rights\s*basis)\s*:(?:\*\*)?\s*.*$",
    re.IGNORECASE,
)
ADMIN_SECTION = re.compile(r"^\s*#{1,6}\s+(?:provenance(?: and limitations)?|review metadata|administrative metadata|corpus metadata)\s*$", re.IGNORECASE)
FRONTMATTER_LINE = re.compile(r"^---\s*$")


@dataclass(frozen=True)
class CleaningResult:
    text: str
    removed_lines: tuple[str, ...]


def clean_corpus_text(text: str) -> CleaningResult:
    """Remove explicit one-line administrative labels without rewriting prose."""
    if not isinstance(text, str):
        raise TypeError("Corpus text must be a string.")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept: list[str] = []
    removed: list[str] = []
    in_frontmatter = False
    frontmatter_seen = False
    in_admin_tail = False
    for index, line in enumerate(lines):
        if in_admin_tail:
            removed.append(line)
            continue
        if ADMIN_SECTION.match(line):
            in_admin_tail = True
            removed.append(line)
            continue
        if index == 0 and FRONTMATTER_LINE.match(line):
            in_frontmatter = True
            frontmatter_seen = True
            removed.append(line)
            continue
        if in_frontmatter:
            removed.append(line)
            if FRONTMATTER_LINE.match(line):
                in_frontmatter = False
            continue
        if ADMIN_LINE.match(line):
            removed.append(line)
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    # Keep an unmatched opening delimiter rather than silently deleting the
    # remainder of a malformed document's body.
    if frontmatter_seen and in_frontmatter:
        restored = "\n".join(lines).strip()
        return CleaningResult(restored, ())
    return CleaningResult(cleaned, tuple(removed))


def audit_corpus_text(text: str) -> dict:
    result = clean_corpus_text(text)
    words_before = len(text.split())
    words_after = len(result.text.split())
    return {
        "original_characters": len(text),
        "cleaned_characters": len(result.text),
        "words_before": words_before,
        "words_after": words_after,
        "removed_line_count": len(result.removed_lines),
        "removed_lines": list(result.removed_lines),
        "has_training_content": bool(result.text),
        "pending_review_label_removed": any("pending independent human review" in line.lower() for line in result.removed_lines),
    }
