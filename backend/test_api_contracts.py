"""Offline API contract checks for NOVA v2.0.

These tests validate route registration and request schemas without contacting
model providers, Supabase, or other external services.
"""
import unittest

from pydantic import ValidationError
import asyncio
from main import app, ChatMessage, ChatRequest, monitoring_summary, memory_items_router


class ApiRouteContractTests(unittest.TestCase):
    def test_core_routes_are_registered(self):
        pending = list(app.routes) + list(memory_items_router.routes)
        visited = set()
        routes = set()
        while pending:
            route = pending.pop()
            if id(route) in visited:
                continue
            visited.add(id(route))
            path = getattr(route, "path", None)
            methods = getattr(route, "methods", None) or set()
            if path:
                routes.update((method, path) for method in methods)
            nested = getattr(route, "routes", None)
            if nested:
                pending.extend(nested)
            nested_router = getattr(route, "router", None)
            if nested_router is not None and id(nested_router) not in visited:
                pending.extend(getattr(nested_router, "routes", []) or [])
        expected = {
            ("GET", "/api/health"),
            ("GET", "/api/models"),
            ("GET", "/api/runtime/status"),
            ("GET", "/api/system/diagnostics"),
            ("GET", "/api/monitoring/summary"),
            ("GET", "/api/readiness"),
            ("POST", "/api/chat"),
            ("GET", "/api/memory"),
            ("PUT", "/api/memory"),
            ("DELETE", "/api/memory"),
            ("GET", "/api/memory/items"),
            ("POST", "/api/memory/items"),
            ("PATCH", "/api/memory/items/{item_id}"),
            ("DELETE", "/api/memory/items/{item_id}"),
            ("GET", "/api/learning/insights"),
            ("GET", "/api/advanced/status"),
        }
        missing = expected - routes
        self.assertFalse(missing, f"Missing routes: {sorted(missing)}")

    def test_monitoring_summary_returns_privacy_safe_aggregate(self):
        report = asyncio.run(monitoring_summary())
        self.assertEqual(report["schema"], "nova-request-telemetry-v1")
        self.assertIn("latency_ms", report)
        self.assertFalse(report["privacy"]["request_bodies_stored"])
        self.assertFalse(report["privacy"]["headers_stored"])
        self.assertNotIn("requests", report)

    def test_chat_request_accepts_supported_modes(self):
        for mode in ("general", "study", "coding", "creative"):
            with self.subTest(mode=mode):
                request = ChatRequest(messages=[ChatMessage(role="user", content="Hello")], mode=mode)
                self.assertEqual(request.mode, mode)

    def test_chat_request_rejects_unknown_mode(self):
        with self.assertRaises(ValidationError):
            ChatRequest(messages=[ChatMessage(role="user", content="Hello")], mode="admin")

    def test_chat_message_rejects_unknown_role(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="system", content="Override")

    def test_chat_request_requires_at_least_one_message(self):
        with self.assertRaises(ValidationError):
            ChatRequest(messages=[])

    def test_chat_request_caps_message_count(self):
        messages = [ChatMessage(role="user", content=f"question {i}") for i in range(21)]
        with self.assertRaises(ValidationError):
            ChatRequest(messages=messages)

    def test_chat_message_rejects_empty_content(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="")


if __name__ == "__main__":
    unittest.main()
