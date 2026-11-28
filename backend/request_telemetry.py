"""Privacy-minimizing, bounded in-process request telemetry for NOVA."""
from __future__ import annotations
from collections import Counter, deque
from threading import Lock
from uuid import uuid4

class RequestTelemetry:
    """Keep route templates, status codes, durations and fallback counts only."""
    def __init__(self, max_events: int = 500):
        if type(max_events) is not int or not 1 <= max_events <= 10000:
            raise ValueError("max_events must be between 1 and 10000")
        self._events = deque(maxlen=max_events)
        self._lock = Lock()
        self._fallback_total = 0

    @staticmethod
    def new_request_id() -> str:
        return str(uuid4())

    def record_request(self, route: str, status_code: int, duration_ms: float) -> None:
        route = route if isinstance(route, str) and route.startswith("/") else "/unknown"
        status = status_code if type(status_code) is int and 100 <= status_code <= 599 else 500
        duration = duration_ms if isinstance(duration_ms, (int, float)) and duration_ms >= 0 else 0.0
        with self._lock:
            self._events.append({"route": route[:160], "status": status,
                                 "duration_ms": round(min(float(duration), 600000.0), 2)})

    def record_fallback(self, count: int = 1) -> None:
        if type(count) is not int or count < 0:
            return
        with self._lock:
            self._fallback_total += min(count, 100)

    def snapshot(self) -> dict:
        with self._lock:
            events, fallbacks = list(self._events), self._fallback_total
        durations = sorted(x["duration_ms"] for x in events)
        statuses, routes = Counter(str(x["status"]) for x in events), Counter(x["route"] for x in events)
        def percentile(fraction):
            if not durations:
                return None
            return durations[min(len(durations)-1, int((len(durations)-1)*fraction))]
        return {
            "schema": "nova-request-telemetry-v1", "window_events": len(events),
            "retention_limit": self._events.maxlen, "requests_by_status": dict(statuses),
            "top_routes": [{"route": r, "count": n} for r,n in routes.most_common(12)],
            "server_errors": sum(x["status"] >= 500 for x in events),
            "client_errors": sum(400 <= x["status"] < 500 for x in events),
            "latency_ms": {"min": durations[0] if durations else None,
                           "p50": percentile(.50), "p95": percentile(.95),
                           "max": durations[-1] if durations else None},
            "fallback_events_total": fallbacks,
            "privacy": {"request_bodies_stored": False, "headers_stored": False,
                        "client_addresses_stored": False, "query_strings_stored": False},
            "limitations": ["Process-local counters reset on restart.",
                "Only a bounded recent request window is retained.",
                "Latency percentiles are approximate, not an SLA.",
                "No prompt, response, authorization header or client address is retained."]
        }

telemetry = RequestTelemetry()
