import unittest

from model_fallback import fallback_candidates, retryable_http_status, fallback_event


class ModelFallbackTests(unittest.TestCase):
    def test_disabled_returns_only_requested_model(self):
        self.assertEqual(fallback_candidates("primary", ["primary", "backup"], False), ["primary"])

    def test_enabled_uses_one_allowlisted_alternative(self):
        self.assertEqual(fallback_candidates("primary", ["primary", "backup", "third"], True),
                         ["primary", "backup"])

    def test_requested_non_allowlisted_model_fails_closed(self):
        with self.assertRaises(ValueError):
            fallback_candidates("unapproved", ["primary", "backup"], True)

    def test_single_model_has_no_fallback(self):
        self.assertEqual(fallback_candidates("primary", ["primary"], True), ["primary"])

    def test_retryable_statuses_are_narrow(self):
        for status in (429, 500, 502, 503, 504):
            self.assertTrue(retryable_http_status(status))
        for status in (400, 401, 403, 404, 422):
            self.assertFalse(retryable_http_status(status))

    def test_fallback_event_contains_no_provider_payload(self):
        event = fallback_event("backup-model", "timeout")
        self.assertEqual(event, {"model": "backup-model", "reason": "timeout"})
        self.assertNotIn("api_key", repr(event))
        self.assertNotIn("url", repr(event))

    def test_unknown_reason_is_normalized(self):
        self.assertEqual(fallback_event("backup", "secret-bearing-error")["reason"],
                         "provider_unavailable")


if __name__ == "__main__":
    unittest.main()
