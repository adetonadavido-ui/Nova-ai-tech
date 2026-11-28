import unittest
from types import SimpleNamespace

from nova_core import resolve_runtime, runtime_public_status, runtime_route_url, runtime_route_url


def settings(**overrides):
    values = {
        "nova_model_backend": "hosted",
        "nova_ai_base_url": "https://provider.example/v1",
        "nova_ai_api_key": "hosted-secret",
        "nova_ai_model": "hosted-model",
        "nova_local_model_base_url": "",
        "nova_local_model_name": "",
        "nova_local_model_api_key": "",
        "nova_open_model_id": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class RuntimeResolutionTests(unittest.TestCase):
    def test_hosted_runtime_is_preserved(self):
        runtime = resolve_runtime(settings())
        self.assertEqual(runtime.backend, "hosted")
        self.assertTrue(runtime.configured)
        self.assertEqual(runtime.default_model, "hosted-model")

    def test_localhost_http_is_allowed_for_development(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="http://127.0.0.1:8000/v1",
            nova_local_model_name="nova-scratch",
        ))
        self.assertTrue(runtime.configured)

    def test_private_lan_http_is_allowed(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="http://10.0.0.12:8000/v1",
            nova_local_model_name="nova-scratch",
        ))
        self.assertTrue(runtime.configured)

    def test_remote_https_requires_long_secret(self):
        base = {
            "nova_model_backend": "local",
            "nova_local_model_base_url": "https://inference.example/v1",
            "nova_local_model_name": "nova-scratch",
        }
        self.assertFalse(resolve_runtime(settings(**base, nova_local_model_api_key="short")).configured)
        self.assertTrue(resolve_runtime(settings(**base, nova_local_model_api_key="a" * 32)).configured)

    def test_remote_plain_http_is_rejected(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="http://inference.example/v1",
            nova_local_model_name="nova-scratch",
            nova_local_model_api_key="a" * 32,
        ))
        self.assertFalse(runtime.configured)

    def test_url_embedded_credentials_are_rejected(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="https://user:pass@inference.example/v1",
            nova_local_model_name="nova-scratch",
            nova_local_model_api_key="a" * 32,
        ))
        self.assertFalse(runtime.configured)

    def test_url_query_and_fragment_are_rejected(self):
        for suffix in ("?token=leak", "#fragment"):
            with self.subTest(suffix=suffix):
                runtime = resolve_runtime(settings(
                    nova_model_backend="local",
                    nova_local_model_base_url="https://inference.example/v1" + suffix,
                    nova_local_model_name="nova-scratch",
                    nova_local_model_api_key="a" * 32,
                ))
                self.assertFalse(runtime.configured)

    def test_malformed_ipv6_endpoint_fails_closed(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="http://[invalid/v1",
            nova_local_model_name="nova-scratch",
        ))
        self.assertFalse(runtime.configured)

    def test_out_of_range_endpoint_port_fails_closed(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="https://inference.example:99999/v1",
            nova_local_model_name="nova-scratch",
            nova_local_model_api_key="a" * 32,
        ))
        self.assertFalse(runtime.configured)

    def test_missing_local_model_name_is_rejected(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="https://inference.example/v1",
            nova_local_model_api_key="a" * 32,
        ))
        self.assertFalse(runtime.configured)

    def test_public_status_never_contains_secret_or_endpoint(self):
        configured = settings(
            nova_model_backend="local",
            nova_local_model_base_url="https://inference.example/private/v1",
            nova_local_model_name="nova-scratch",
            nova_local_model_api_key="a" * 32,
        )
        status = runtime_public_status(configured)
        serialized = repr(status)
        self.assertNotIn("inference.example", serialized)
        self.assertNotIn("a" * 32, serialized)
        self.assertTrue(status["configured"])

    def test_runtime_routes_preserve_v1_base_path(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="https://inference.example/v1/",
            nova_local_model_name="nova-scratch",
            nova_local_model_api_key="a" * 32,
        ))
        self.assertEqual(runtime_route_url(runtime, "models"), "https://inference.example/v1/models")
        self.assertEqual(runtime_route_url(runtime, "chat/completions"), "https://inference.example/v1/chat/completions")

    def test_runtime_route_rejects_unapproved_path(self):
        runtime = resolve_runtime(settings())
        with self.assertRaises(ValueError):
            runtime_route_url(runtime, "../admin")

    def test_openai_compatible_routes_are_joined_exactly_once(self):
        runtime = resolve_runtime(settings(
            nova_model_backend="local",
            nova_local_model_base_url="https://inference.example/v1/",
            nova_local_model_name="nova-scratch",
            nova_local_model_api_key="a" * 32,
        ))
        self.assertEqual(runtime_route_url(runtime, "models"), "https://inference.example/v1/models")
        self.assertEqual(runtime_route_url(runtime, "chat/completions"), "https://inference.example/v1/chat/completions")

    def test_runtime_route_rejects_unapproved_paths(self):
        runtime = resolve_runtime(settings())
        with self.assertRaises(ValueError):
            runtime_route_url(runtime, "admin/secrets")


if __name__ == "__main__":
    unittest.main()
