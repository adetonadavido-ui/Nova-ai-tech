import unittest
from request_telemetry import RequestTelemetry

class RequestTelemetryTests(unittest.TestCase):
    def test_request_ids_are_unique(self):
        self.assertNotEqual(RequestTelemetry.new_request_id(), RequestTelemetry.new_request_id())
    def test_aggregate_only(self):
        t=RequestTelemetry(); t.record_request("/api/chat",200,12.345)
        r=t.snapshot(); self.assertEqual(r["window_events"],1)
        self.assertEqual(r["latency_ms"]["min"],12.35)
        self.assertFalse(r["privacy"]["request_bodies_stored"])
    def test_bounded_retention(self):
        t=RequestTelemetry(3)
        for i in range(5): t.record_request("/api/chat",200,i)
        self.assertEqual(t.snapshot()["window_events"],3)
    def test_status_counts(self):
        t=RequestTelemetry()
        for s in (200,400,429,500,503): t.record_request("/api/chat",s,1)
        r=t.snapshot(); self.assertEqual(r["client_errors"],2); self.assertEqual(r["server_errors"],2)
    def test_empty_latency(self):
        self.assertIsNone(RequestTelemetry().snapshot()["latency_ms"]["p50"])
    def test_fallback_count(self):
        t=RequestTelemetry(); t.record_fallback(2)
        self.assertEqual(t.snapshot()["fallback_events_total"],2)
    def test_invalid_fallback_count_ignored(self):
        t=RequestTelemetry(); t.record_fallback(-1); t.record_fallback("x")
        self.assertEqual(t.snapshot()["fallback_events_total"],0)
    def test_invalid_route_and_status_sanitized(self):
        t=RequestTelemetry(); t.record_request("https://private.test/?token=x",999,-2)
        r=t.snapshot(); self.assertEqual(r["top_routes"][0]["route"],"/unknown")
        self.assertNotIn("private.test",repr(r))
    def test_route_bounded(self):
        t=RequestTelemetry(); t.record_request("/"+"a"*500,200,1)
        self.assertLessEqual(len(t.snapshot()["top_routes"][0]["route"]),160)
    def test_invalid_limit(self):
        for n in (0,-1,10001,True):
            with self.assertRaises(ValueError): RequestTelemetry(n)

if __name__=="__main__": unittest.main()
