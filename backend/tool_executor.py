"""Permission-aware execution for NOVA public research and knowledge tools."""
from __future__ import annotations

import hashlib

from research_synthesis import build_research_questions, identify_unanswered_questions
from source_reader import read_search_result_pages
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import httpx
from fastapi import HTTPException

SEARCH_ENDPOINT = "https://html.duckduckgo.com/html/"
MAX_WEB_RESULTS = 5


class _DuckDuckGoParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self._anchor = None
        self._current_result = None
        self._snippet_tag = None
        self._snippet_parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._anchor = {"href": attrs.get("href", ""), "title": "", "snippet": ""}
        if "result__snippet" in classes:
            self._snippet_tag = tag
            self._snippet_parts = []

    def handle_data(self, data):
        text = " ".join(data.split())
        if not text:
            return
        if self._anchor is not None:
            self._anchor["title"] = (self._anchor["title"] + " " + text).strip()
        if self._snippet_tag is not None:
            self._snippet_parts.append(text)

    def handle_endtag(self, tag):
        if tag == "a" and self._anchor is not None:
            if self._anchor.get("href"):
                self.results.append(self._anchor)
                self._current_result = self._anchor
            self._anchor = None
        if self._snippet_tag == tag:
            snippet = " ".join(self._snippet_parts).strip()[:700]
            if self._current_result is not None:
                self._current_result["snippet"] = snippet
            self._snippet_tag = None
            self._snippet_parts = []


def _normalise_result_url(raw: str) -> str | None:
    if not raw:
        return None
    parsed = urlsplit(raw)
    candidate = raw
    if parsed.path.endswith("/l/") or "duckduckgo.com/l/" in raw:
        candidate = parse_qs(parsed.query).get("uddg", [None])[0] or ""
    parsed = urlsplit(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    if parsed.hostname.lower() in {"localhost", "127.0.0.1", "::1"}:
        return None
    return candidate[:2000]


async def search_public_web(query: str, limit: int = MAX_WEB_RESULTS) -> list[dict]:
    """Search a fixed public provider; return links/snippets, never fetch result pages."""
    clean = " ".join(query.split())[:400]
    if len(clean) < 2:
        return []
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=6.0),
            follow_redirects=False,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; NOVAResearch/1.0)",
                "Accept": "text/html,application/xhtml+xml",
            },
        ) as client:
            response = await client.get(SEARCH_ENDPOINT, params={"q": clean})
            response.raise_for_status()
        parser = _DuckDuckGoParser()
        parser.feed(response.text[:1_000_000])
        output, seen = [], set()
        for item in parser.results:
            url = _normalise_result_url(item.get("href", ""))
            title = item.get("title", "").strip()
            if not url or not title or url in seen:
                continue
            seen.add(url)
            output.append({
                "filename": title,
                "chunk_id": "web-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:20],
                "match_type": "web_search",
                "chunk_content": item.get("snippet", "").strip() or "No search snippet was supplied.",
                "source_url": url,
                "domain": (urlsplit(url).hostname or "").lower(),
                "permission_scope": "public_web",
            })
            if len(output) >= max(1, min(limit, MAX_WEB_RESULTS)):
                break
        return output
    except (httpx.HTTPError, ValueError, TypeError):
        return []


async def execute_multi_stage_web_research(query: str) -> tuple[list[dict], dict]:
    """Run three focused searches and at most two targeted follow-up searches."""
    questions = build_research_questions(query, limit=3)
    results_by_question: dict[str, list[dict]] = {}
    batches = []
    merged: dict[str, dict] = {}

    async def collect(question: dict, stage: str, search_query: str, limit: int):
        rows = await search_public_web(search_query, limit=limit)
        question_id = question["question_id"]
        results_by_question.setdefault(question_id, []).extend(rows)
        evidence_ids = []
        for row in rows:
            source_id = str(row.get("chunk_id") or "")
            if not source_id:
                continue
            evidence_ids.append(source_id)
            if source_id not in merged:
                merged[source_id] = row
                row["research_question_ids"] = [question_id]
                row["research_stages"] = [stage]
                row["research_queries"] = [search_query]
            else:
                existing = merged[source_id]
                if question_id not in existing.setdefault("research_question_ids", []):
                    existing["research_question_ids"].append(question_id)
                if stage not in existing.setdefault("research_stages", []):
                    existing["research_stages"].append(stage)
                if search_query not in existing.setdefault("research_queries", []):
                    existing["research_queries"].append(search_query)
        batches.append({
            "batch_id": f"batch-{len(batches) + 1}",
            "stage": stage,
            "question_id": question_id,
            "question": question["question"],
            "search_query": search_query,
            "result_count": len(rows),
            "evidence_source_ids": evidence_ids,
            "status": "results_found" if rows else "no_results",
        })
        return rows

    for question in questions:
        await collect(question, "initial", question["question"], limit=4)

    # A dedicated pass ensures multipart requests still search for original records.
    primary_question = {
        "question_id": "RQ_PRIMARY",
        "question": f"Which official primary-source records, datasets or original documents directly support: {query}",
    }
    primary_query = f"{query} official primary source original dataset government report"
    await collect(primary_question, "primary_source", primary_query, limit=4)

    gaps = identify_unanswered_questions(questions, results_by_question, query)
    follow_up_attempts = []
    for gap in gaps[:2]:
        question = next(item for item in questions if item["question_id"] == gap["question_id"])
        follow_query = f"{question['question']} primary sources official data independent evidence"
        follow_up_attempts.append({
            "question_id": question["question_id"],
            "reason": gap["reason"],
            "search_query": follow_query,
        })
        await collect(question, "follow_up", follow_query, limit=3)

    unresolved = []
    resolved = []
    for gap in gaps:
        follow_rows = [
            batch for batch in batches
            if batch["question_id"] == gap["question_id"] and batch["stage"] == "follow_up"
        ]
        follow_count = sum(item["result_count"] for item in follow_rows)
        if follow_count:
            resolved.append({
                "question_id": gap["question_id"],
                "question": gap["question"],
                "status": "follow_up_found_evidence",
                "note": "A follow-up search found additional material; this does not guarantee independent corroboration.",
            })
        elif not follow_rows:
            unresolved.append({
                "question_id": gap["question_id"],
                "question": gap["question"],
                "status": "not_retried_search_budget",
                "note": "This question remained outside the two-search follow-up budget.",
            })
        else:
            unresolved.append({
                "question_id": gap["question_id"],
                "question": gap["question"],
                "status": "unresolved_after_retry",
                "note": "No usable result was found in the bounded follow-up search.",
            })

    merged_sources = list(merged.values())
    page_reading = await read_search_result_pages(merged_sources, query, limit=6)

    return merged_sources, {
        "page_reading": page_reading,
        "question_batches": batches,
        "unanswered_questions": gaps,
        "follow_up_attempts": follow_up_attempts,
        "resolved_by_follow_up": resolved,
        "unresolved_questions": unresolved,
        "search_budget": {
            "max_initial_questions": 3,
            "max_primary_source_searches": 1,
            "max_follow_up_searches": 2,
            "max_total_searches": 6,
            "actual_searches": len(batches),
            "max_results_per_search": 4,
            "follow_up_results_per_search": 3,
        },
        "execution_note": "Question generation is deterministic; searches ran sequentially. This is a bounded research loop, not autonomous unlimited browsing.",
    }


async def execute_selected_tools(request, plan: dict, query: str, use_knowledge: bool) -> tuple[list[dict], list[dict]]:
    """Execute only allowlisted tools whose permission conditions are satisfied."""
    sources, audit = [], []
    has_bearer = request.headers.get("authorization", "").lower().startswith("bearer ")

    for tool in plan.get("tool_plan", []):
        tool_id = tool.get("id")
        if tool_id == "web_search":
            if "public_web_search" not in tool.get("permissions", ["public_web_search"]):
                tool["execution"] = "denied"
                tool["reason"] = "The tool did not declare the required permission."
                audit.append({"tool_id": tool_id, "permission": "public_web_search", "authorized": False, "status": "denied"})
                continue
            results, research_batches = await execute_multi_stage_web_research(query)
            sources.extend(results)
            tool["execution"] = "executed" if results else "no_results"
            tool["result_count"] = len(results)
            tool["research_question_count"] = len(research_batches.get("question_batches", []))
            tool["reason"] = (
                "Multi-stage research completed; up to six search-result pages were safely read and relevant passages extracted, with publication-date metadata and snippet fallback where fetching failed."
                if results else
                "The multi-stage public searches returned no usable results or were temporarily unavailable."
            )
            audit.append({
                "tool_id": tool_id, "permission": "public_web_search",
                "authorized": True, "scope": "public_web_only",
                "status": tool["execution"], "result_count": len(results),
                "research_batches": research_batches,
            })
        elif tool_id == "knowledge_base":
            permissions = set(tool.get("permissions", []))
            if "read_shared_core_knowledge" not in permissions:
                tool["execution"] = "denied"
                tool["reason"] = "The tool did not declare permission to read shared NOVA-Core knowledge."
                audit.append({"tool_id": tool_id, "permission": "read_shared_core_knowledge", "authorized": False, "status": "denied"})
                continue
            if use_knowledge:
                try:
                    from knowledge_api import retrieve_knowledge_for_chat
                    knowledge_rows = await retrieve_knowledge_for_chat(request, query)
                    scope = "private_library_and_shared_core" if has_bearer else "shared_core_only"
                except HTTPException:
                    from builtin_knowledge import search_builtin
                    knowledge_rows = search_builtin(query, limit=5)
                    scope = "shared_core_only"
            else:
                # Shared NOVA-owned references are available by default. This path
                # never reads a user's private library or requires sign-in.
                from builtin_knowledge import search_builtin
                knowledge_rows = search_builtin(query, limit=5)
                scope = "shared_core_only"
            for row in knowledge_rows:
                row.setdefault("permission_scope", scope)
            sources.extend(knowledge_rows)
            tool["execution"] = "executed" if knowledge_rows else "no_results"
            tool["result_count"] = len(knowledge_rows)
            tool["permission_scope"] = scope
            tool["reason"] = (
                "Retrieved shared NOVA-Core references and the signed-in user's own library after explicit opt-in."
                if scope == "private_library_and_shared_core"
                else "Retrieved shared NOVA-Core references only; private library access was not requested or granted."
            )
            audit.append({
                "tool_id": tool_id, "permission": "read_shared_core_knowledge",
                "authorized": True, "scope": scope, "status": tool["execution"],
                "result_count": len(knowledge_rows), "user_opt_in": use_knowledge,
                "private_library_accessed": scope == "private_library_and_shared_core",
            })
    return sources, audit
