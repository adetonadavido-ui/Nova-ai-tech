"""Permission-aware execution for NOVA public research and knowledge tools."""
from __future__ import annotations

import hashlib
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
            results = await search_public_web(query)
            sources.extend(results)
            tool["execution"] = "executed" if results else "no_results"
            tool["result_count"] = len(results)
            tool["reason"] = (
                "Public search completed; results are links and snippets, not independently verified page contents."
                if results else
                "The public search returned no usable results or was temporarily unavailable."
            )
            audit.append({
                "tool_id": tool_id, "permission": "public_web_search",
                "authorized": True, "scope": "public_web_only",
                "status": tool["execution"], "result_count": len(results),
            })
        elif tool_id == "knowledge_base":
            if not use_knowledge:
                tool["execution"] = "skipped"
                tool["reason"] = "The user has not enabled Use my library for this request."
                audit.append({"tool_id": tool_id, "permission": "read_own_knowledge", "authorized": False, "status": "skipped_user_choice"})
                continue
            try:
                from knowledge_api import retrieve_knowledge_for_chat
                knowledge_rows = await retrieve_knowledge_for_chat(request, query)
                scope = "private_library_and_shared_core" if has_bearer else "shared_core_only"
            except HTTPException:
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
                "Retrieved the signed-in user's own private library plus shared core passages."
                if scope == "private_library_and_shared_core"
                else "Retrieved shared NOVA core knowledge only; no private library access was granted."
            )
            audit.append({
                "tool_id": tool_id, "permission": "read_own_knowledge",
                "authorized": scope == "private_library_and_shared_core",
                "scope": scope, "status": tool["execution"],
                "result_count": len(knowledge_rows), "user_opt_in": True,
            })
    return sources, audit
