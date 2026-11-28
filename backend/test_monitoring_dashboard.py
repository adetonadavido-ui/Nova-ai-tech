"""Static integration checks for the NOVA operations dashboard."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "frontend" / "monitoring.html"
SCRIPT = ROOT / "frontend" / "monitoring.js"


class MonitoringDashboardTests(unittest.TestCase):
    def test_dashboard_assets_exist(self):
        self.assertTrue(PAGE.is_file())
        self.assertTrue(SCRIPT.is_file())

    def test_page_loads_dashboard_script(self):
        html = PAGE.read_text(encoding="utf-8")
        self.assertIn('<script src="monitoring.js" defer></script>', html)
        self.assertIn('id="refresh"', html)

    def test_dashboard_uses_operational_api_contracts(self):
        script = SCRIPT.read_text(encoding="utf-8")
        for endpoint in (
            "/api/health",
            "/api/system/diagnostics",
            "/api/monitoring/summary",
            "/api/readiness",
            "/api/runtime/status",
        ):
            with self.subTest(endpoint=endpoint):
                self.assertIn(endpoint, script)

    def test_dashboard_does_not_render_private_prompt_or_secret_fields(self):
        script = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("authorization", script.lower())
        self.assertNotIn("prompt_content", script.lower())
        self.assertNotIn("api_key", script.lower())
        self.assertIn("textContent", script)


if __name__ == "__main__":
    unittest.main()
