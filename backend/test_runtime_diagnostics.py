import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from runtime_diagnostics import inspect_runtime


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=httpx.Request("GET", "https://private.invalid/v1/models"), response=httpx.Response(self.status_code))

    def json(self):
        return self._payload


class FakeClient:
    def __init__(self, response=None, error=None, **kwargs):
        self.response = response
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, *args, **kwargs):
        if self.error:
            raise self.error
        return self.response


class RuntimeDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    def runtime(self):
        return SimpleNamespace(
            backend="local",
            configured=True,
            base_url="https://private.invalid/v1",
            api_key="never-return-this-secret",
            default_model="nova-scratch",
        )

    async def test_matching_model_is_ready(self):
        response = FakeResponse(200, {"data": [{"id": "nova-scratch"}]})
        with patch("runtime_diagnostics.httpx.AsyncClient", side_effect=lambda **kw: FakeClient(response=response)):
            result = await inspect_runtime(self.runtime())
        self.assertEqual(result["status"], "ready")
        self.assertTrue(result["selected_model_listed"])
        self.assertNotIn("never-return-this-secret", repr(result))
        self.assertNotIn("private.invalid", repr(result))

    async def test_authentication_rejection_is_reported_without_secret(self):
        response = FakeResponse(401)
        with patch("runtime_diagnostics.httpx.AsyncClient", side_effect=lambda **kw: FakeClient(response=response)):
            result = await inspect_runtime(self.runtime())
        self.assertEqual(result["status"], "authentication_rejected")
        self.assertNotIn("never-return-this-secret", repr(result))

    async def test_unsupported_model_list_does_not_claim_ready(self):
        response = FakeResponse(404)
        with patch("runtime_diagnostics.httpx.AsyncClient", side_effect=lambda **kw: FakeClient(response=response)):
            result = await inspect_runtime(self.runtime())
        self.assertEqual(result["status"], "model_list_unsupported")
        self.assertTrue(result["endpoint_reachable"])

    async def test_timeout_is_reported(self):
        error = httpx.TimeoutException("timeout")
        with patch("runtime_diagnostics.httpx.AsyncClient", side_effect=lambda **kw: FakeClient(error=error)):
            result = await inspect_runtime(self.runtime())
        self.assertEqual(result["status"], "timeout")

    async def test_unconfigured_runtime_does_not_make_request(self):
        runtime = SimpleNamespace(
            backend="local", configured=False, base_url="", api_key="", default_model=""
        )
        with patch("runtime_diagnostics.httpx.AsyncClient") as client:
            result = await inspect_runtime(runtime)
        client.assert_not_called()
        self.assertEqual(result["status"], "not_configured")


if __name__ == "__main__":
    unittest.main()
