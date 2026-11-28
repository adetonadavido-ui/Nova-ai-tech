"""Safe, bounded full-page reader for NOVA's public research results.

Only validated search-result URLs are passed here. DNS answers are pinned by the
aiohttp resolver after rejecting every non-global address; redirects are manual
and revalidated at every hop. Page HTML is parsed as inert text, never executed.
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import re
import socket
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit

import aiohttp

MAX_PAGE_BYTES = 1_500_000
MAX_REDIRECTS = 3
MAX_PAGES = 6
MAX_CONCURRENCY = 3
MAX_PASSAGES = 4
MAX_PAGE_TEXT = 12_000
ALLOWED_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "blockquote", "pre", "td"}
SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "iframe", "form", "nav", "footer", "header"}
DATE_KEYS = {
    "article:published_time", "datepublished", "date", "pubdate",
    "publishdate", "datecreated", "dc.date", "dc.date.issued",
    "parsely-pub-date", "sailthru.date",
}
PRIMARY_SUFFIXES = (".gov", ".gov.uk", ".gov.ng", ".edu", ".edu.ng", ".int")
PRIMARY_HOSTS = ("who.int", "un.org", "europa.eu", "data.worldbank.org", "imf.org")


def _validated_url(raw: str) -> str:
    if not isinstance(raw, str) or len(raw) > 2048:
        raise ValueError("invalid_url")
    parsed = urlsplit(raw.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("unsupported_url")
    if parsed.username or parsed.password:
        raise ValueError("url_credentials_rejected")
    if parsed.fragment:
        parsed = parsed._replace(fragment="")
    host = parsed.hostname.rstrip(".").lower()
    if not host or "%" in host or host in {"localhost", "localhost.localdomain"}:
        raise ValueError("local_host_rejected")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid_port") from exc
    if port is not None and port not in {80, 443}:
        raise ValueError("nonstandard_port_rejected")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise ValueError("invalid_hostname") from exc
    else:
        if not literal.is_global:
            raise ValueError("non_public_ip_rejected")
    netloc = host
    if port is not None:
        netloc = f"{host}:{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path or "/", parsed.query, ""))


class _PublicOnlyResolver(aiohttp.abc.AbstractResolver):
    """Resolve once per connection and return only globally routable IPs."""

    async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
        try:
            literal = ipaddress.ip_address(host)
            addresses = [str(literal)]
        except ValueError:
            loop = asyncio.get_running_loop()
            infos = await loop.getaddrinfo(host, port, family=family, type=socket.SOCK_STREAM)
            addresses = list(dict.fromkeys(info[4][0] for info in infos))
        if not addresses:
            raise OSError("DNS returned no addresses")
        parsed = [ipaddress.ip_address(item) for item in addresses]
        if any(not item.is_global for item in parsed):
            raise OSError("DNS resolved to a non-public address")
        return [
            {
                "hostname": host,
                "host": address,
                "port": port,
                "family": socket.AF_INET6 if ":" in address else socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            }
            for address in addresses
        ]

    async def close(self):
        return None


class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.meta = {}
        self.blocks = []
        self._total_block_chars = 0
        self._title = False
        self._skip = 0
        self._block_tag = None
        self._block_parts = []

    def handle_starttag(self, tag, attrs):
        attrs = {str(k).lower(): str(v or "") for k, v in attrs}
        if tag in SKIP_TAGS:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "title":
            self._title = True
        if tag == "meta":
            key = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
            value = attrs.get("content", "").strip()
            if key and value:
                self.meta[key] = value[:300]
        if tag in BLOCK_TAGS:
            self._flush()
            self._block_tag = tag
            self._block_parts = []

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
            return
        if self._skip:
            return
        if tag == "title":
            self._title = False
        if self._block_tag == tag:
            self._flush()

    def handle_data(self, data):
        if self._skip:
            return
        value = " ".join(data.split())
        if not value:
            return
        if self._title:
            self.title_parts.append(value)
        if self._block_tag:
            self._block_parts.append(value)

    def _flush(self):
        value = " ".join(self._block_parts).strip()
        if len(value) >= 35 and len(self.blocks) < 2000 and self._total_block_chars < MAX_PAGE_TEXT:
            bounded = value[:min(1200, MAX_PAGE_TEXT - self._total_block_chars)]
            if len(bounded) >= 35:
                self.blocks.append(bounded)
                self._total_block_chars += len(bounded)
        self._block_tag = None
        self._block_parts = []


def _date_from_meta(meta: dict, text: str) -> tuple[str | None, str | None]:
    for key, value in meta.items():
        if key in DATE_KEYS or key.endswith("datepublished"):
            match = re.search(r"\b(19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}(?:[T ][0-9:.+Z-]+)?", value)
            if match:
                return match.group(0)[:40], key
    patterns = (
        r'"datePublished"\s*:\s*"([^"]{8,40})"',
        r'"dateCreated"\s*:\s*"([^"]{8,40})"',
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return match.group(1), "json_ld"
    return None, None


def _terms(query: str) -> set[str]:
    ignored = {"what", "when", "where", "which", "with", "from", "that", "this", "about", "into", "their", "there", "have", "does", "will", "could", "should", "primary", "source", "sources", "evidence"}
    return {item for item in re.findall(r"[a-z0-9]{3,}", query.casefold()) if item not in ignored}


def _select_passages(blocks: list[str], query: str) -> list[str]:
    terms = _terms(query)
    scored = []
    for index, block in enumerate(blocks):
        words = set(re.findall(r"[a-z0-9]{3,}", block.casefold()))
        overlap = len(terms & words)
        score = overlap / max(1, len(terms)) if terms else 0
        if score > 0 or index < 2:
            scored.append((score, index, block))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = []
    for _, _, block in scored[:MAX_PASSAGES]:
        if block not in selected:
            selected.append(block[:1000])
    return selected


def _primary_signal(host: str) -> dict:
    host = (host or "").lower().strip(".")
    trusted = host.endswith(PRIMARY_SUFFIXES) or any(host == item or host.endswith("." + item) for item in PRIMARY_HOSTS)
    return {
        "likely_primary_domain": bool(trusted),
        "basis": "Government, education, intergovernmental or selected institutional domain signal." if trusted else "No primary-publisher domain signal is configured for this host.",
        "caveat": "A domain signal does not prove that this specific page is an original or authoritative record.",
    }


async def _read_one(session: aiohttp.ClientSession, row: dict, query: str, semaphore: asyncio.Semaphore) -> dict:
    original = str(row.get("source_url") or "")
    fallback = str(row.get("chunk_content") or "")
    async with semaphore:
        try:
            current = _validated_url(original)
            response = None
            for hop in range(MAX_REDIRECTS + 1):
                async with session.get(current, allow_redirects=False, headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9"}) as candidate:
                    if candidate.status in {301, 302, 303, 307, 308}:
                        location = candidate.headers.get("Location")
                        if not location or hop >= MAX_REDIRECTS:
                            raise ValueError("redirect_limit_or_missing_location")
                        current = _validated_url(urljoin(current, location))
                        continue
                    if candidate.status < 200 or candidate.status >= 300:
                        raise ValueError(f"http_status_{candidate.status}")
                    content_type = candidate.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                    if content_type not in ALLOWED_TYPES:
                        raise ValueError("unsupported_content_type")
                    length = candidate.headers.get("Content-Length")
                    if length and int(length) > MAX_PAGE_BYTES:
                        raise ValueError("page_too_large")
                    chunks, size = [], 0
                    async for part in candidate.content.iter_chunked(65536):
                        size += len(part)
                        if size > MAX_PAGE_BYTES:
                            raise ValueError("page_too_large")
                        chunks.append(part)
                    body = b"".join(chunks)
                    response = (body, content_type, current)
                    break
            if response is None:
                raise ValueError("no_response")
            body, content_type, final_url = response
            text = body.decode("utf-8", errors="replace")
            if content_type == "text/plain":
                blocks = [re.sub(r"\s+", " ", item).strip() for item in re.split(r"\n\s*\n", text)]
                parser_title = ""
                meta = {}
            else:
                parser = _PageParser()
                parser.feed(text[:MAX_PAGE_BYTES])
                parser.close()
                blocks = parser.blocks
                parser_title = " ".join(parser.title_parts).strip()
                meta = parser.meta
            flat_text = " ".join(blocks)[:MAX_PAGE_TEXT]
            if not flat_text:
                raise ValueError("no_readable_page_text")
            passages = _select_passages(blocks, query)
            if not passages:
                passages = [flat_text[:1200]]
            published, date_source = _date_from_meta(meta, text[:MAX_PAGE_TEXT])
            host = urlsplit(final_url).hostname or ""
            row.update({
                "source_url": final_url,
                "domain": host.lower(),
                "search_snippet": fallback,
                "chunk_content": "\n\n".join(passages)[:4200],
                "research_content": "\n\n".join(passages)[:4200],
                "page_reading": {
                    "status": "full_page_read",
                    "page_title": parser_title[:300] or str(row.get("filename") or "")[:300],
                    "published_date": published,
                    "publication_date_field": date_source,
                    "date_status": "found" if published else "not_found",
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "content_type": content_type,
                    "content_sha256": hashlib.sha256(body).hexdigest(),
                    "bytes_read": len(body),
                    "passage_count": len(passages),
                    "relevant_passages": passages,
                    "primary_source_signal": _primary_signal(host),
                    "final_url": final_url,
                },
            })
            return row
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, UnicodeError) as exc:
            reason = str(exc)[:120] or exc.__class__.__name__
            row["search_snippet"] = fallback
            row["research_content"] = fallback
            row["page_reading"] = {
                "status": "snippet_fallback",
                "published_date": None,
                "date_status": "unavailable",
                "fetch_error": reason,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "primary_source_signal": _primary_signal(str(row.get("domain") or "")),
            }
            return row


async def read_search_result_pages(sources: list[dict], query: str, limit: int = MAX_PAGES) -> dict:
    """Read only a bounded set of validated search-result pages."""
    web_sources = [row for row in sources if row.get("match_type") == "web_search"]
    web_sources.sort(key=lambda row: ("primary_source" not in (row.get("research_stages") or []), str(row.get("source_url") or "")))
    selected = web_sources[:max(1, min(limit, MAX_PAGES))]
    if not selected:
        return {"attempted": 0, "full_page_reads": 0, "snippet_fallbacks": 0, "max_pages": MAX_PAGES}
    resolver = _PublicOnlyResolver()
    connector = aiohttp.TCPConnector(
        resolver=resolver, use_dns_cache=False, limit=MAX_CONCURRENCY,
        enable_cleanup_closed=True, ssl=True,
    )
    timeout = aiohttp.ClientTimeout(total=14, connect=5, sock_read=8)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout, trust_env=False,
        auto_decompress=True, headers={"User-Agent": "NOVAResearchBot/1.0 (+safe read-only research)"},
    ) as session:
        await asyncio.gather(*(_read_one(session, row, query, semaphore) for row in selected))
    full = sum(1 for row in selected if row.get("page_reading", {}).get("status") == "full_page_read")
    return {
        "attempted": len(selected),
        "full_page_reads": full,
        "snippet_fallbacks": len(selected) - full,
        "max_pages": MAX_PAGES,
        "max_bytes_per_page": MAX_PAGE_BYTES,
        "max_redirects": MAX_REDIRECTS,
        "max_concurrency": MAX_CONCURRENCY,
        "safety": "HTTP(S) only; public DNS/IP validation and pinned resolver; manual revalidated redirects; no cookies, scripts or page execution; HTML/plain text only; bounded bytes and timeouts.",
    }
