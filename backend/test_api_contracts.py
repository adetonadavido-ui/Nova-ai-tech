"""Offline API contract checks for NOVA v2.0.

These tests validate route registration and request schemas without contacting
model providers, Supabase, or other external services.
"""
import unittest

from pydantic import ValidationError
from main import app, ChatMessage, ChatRequest


class ApiRouteContractTests(unittest.TestCase):
    def test_core_routes_are_registered(self):
        routes = {
            (method, route.path)
            for route in app.routes
            for method in (getattr(route, "methods", None) or set())
        }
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
        }
        self.assertTrue(expected.issubset(routes))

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
