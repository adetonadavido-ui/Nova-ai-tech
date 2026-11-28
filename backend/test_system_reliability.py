import unittest

from system_reliability import build_system_diagnostics


def base(**overrides):
    values = {
        "runtime_diagnostics": {"status": "ready"},
        "model_configured": True,
        "allowed_model_count": 1,
        "knowledge_configured": True,
        "semantic_search": True,
        "shared_passage_count": 100,
        "scratch_checkpoint_available": False,
        "build_commit": "abc123",
    }
    values.update(overrides)
    return build_system_diagnostics(**values)


class SystemReliabilityTests(unittest.TestCase):
    def test_all_required_components_operational(self):
        report = base()
        self.assertEqual(report["status"], "operational_with_warnings")
        self.assertTrue(report["chat_available"])
        self.assertIn("nova_scratch_checkpoint", report["warnings"])

    def test_missing_model_runtime_blocks_chat(self):
        report = base(model_configured=False, allowed_model_count=0,
                      runtime_diagnostics={"status": "not_configured"})
        self.assertEqual(report["status"], "degraded")
        self.assertFalse(report["chat_available"])
        self.assertIn("chat_model_runtime", report["blockers"])

    def test_unlisted_model_blocks_chat(self):
        report = base(runtime_diagnostics={"status": "selected_model_not_listed"})
        self.assertFalse(report["chat_available"])
        self.assertEqual(report["status"], "degraded")

    def test_optional_private_library_does_not_block_chat(self):
        report = base(knowledge_configured=False)
        self.assertTrue(report["chat_available"])
        self.assertNotIn("private_knowledge_library", report["blockers"])
        self.assertIn("private_knowledge_library", report["warnings"])

    def test_empty_shared_retrieval_is_warning_not_chat_blocker(self):
        report = base(shared_passage_count=0)
        self.assertTrue(report["chat_available"])
        self.assertIn("shared_knowledge_retrieval", report["warnings"])

    def test_scratch_checkpoint_is_separate_from_hosted_chat(self):
        report = base(scratch_checkpoint_available=False)
        self.assertTrue(report["chat_available"])
        scratch = next(x for x in report["checks"] if x["component"] == "nova_scratch_checkpoint")
        self.assertFalse(scratch["required"])

    def test_secret_and_url_fields_are_never_emitted(self):
        report = base()
        serialized = repr(report)
        self.assertNotIn("api_key", serialized)
        self.assertNotIn("provider.example", serialized)
        self.assertFalse(report["security"]["secrets_included"])
        self.assertFalse(report["security"]["provider_urls_included"])

    def test_unknown_status_fails_closed(self):
        report = base(runtime_diagnostics={"status": "secret-bearing-error"})
        self.assertFalse(report["chat_available"])
        self.assertEqual(report["status"], "degraded")

    def test_fallback_setting_is_reported_without_secrets(self):
        report = base(fallback_enabled=True)
        self.assertTrue(report["model_fallback"]["enabled"])
        self.assertNotIn("api_key", repr(report["model_fallback"]))

    def test_build_commit_is_optional(self):
        report = base(build_commit="")
        self.assertIsNone(report["build_commit"])


if __name__ == "__main__":
    unittest.main()
