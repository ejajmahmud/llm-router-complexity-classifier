"""Unit tests for llm-router-complexity-classifier."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from llm_router_complexity_classifier import (
    RouterError,
    RouterPolicy,
    classify_and_route,
    extract_prompt_features,
)
from llm_router_complexity_classifier.cli import main as cli_main


class TestLlmRouterComplexityClassifier(unittest.TestCase):
    def test_simple_prompt_routes_to_fast_tier(self) -> None:
        dec = classify_and_route("Convert 42 Celsius to Fahrenheit.")
        self.assertEqual(dec.tier, "fast")
        self.assertFalse(dec.sla_downgraded)
        self.assertLessEqual(dec.complexity_score, 28.0)

    def test_complex_multi_file_concurrency_routes_to_frontier(self) -> None:
        prompt = (
            "Fix the race condition in `core/worker.py` and `core/queue.py`:\n"
            "1. Must preserve backward-compatible signatures\n"
            "2. Ensure thread-safe lock ordering without deadlock\n"
            "3. Verify O(1) enqueue complexity"
        )
        dec = classify_and_route(prompt)
        self.assertEqual(dec.tier, "frontier")
        self.assertIn("CRITICAL_CONCURRENCY_OR_SECURITY", dec.reason_codes)
        self.assertIn("MULTI_FILE_SCOPE", dec.reason_codes)

    def test_latency_sla_downgrades_frontier_to_fast(self) -> None:
        prompt = "Audit `auth/jwt.py` for auth bypass and race condition across async handlers with strict backward-compatible API."
        strict_policy = RouterPolicy(latency_sla_ms=500)
        dec = classify_and_route(prompt, policy=strict_policy)
        self.assertEqual(dec.tier, "fast")
        self.assertTrue(dec.sla_downgraded)
        self.assertIn("LATENCY_SLA_DOWNGRADE", dec.reason_codes)

    def test_rejects_empty_prompt_and_over_budget_tokens(self) -> None:
        with self.assertRaises(RouterError):
            classify_and_route("   ")
        with self.assertRaises(RouterError):
            classify_and_route("word " * 100, policy=RouterPolicy(max_input_tokens=20))

    def test_extract_features_detects_ambiguity_and_code_fences(self) -> None:
        feat = extract_prompt_features("Maybe somehow make this broken code better:\n```python\ndef f(x): return x.y()\n```")
        self.assertEqual(feat.code_fence_count, 2)
        self.assertGreaterEqual(feat.ambiguity_hits, 3)
        self.assertGreater(feat.code_density, 0.25)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertEqual(len(parsed["results"]), 3)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "prompts.json"
            p.write_text(json.dumps({"prompt": "List the 3 primary colors."}), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            res = json.loads(out.getvalue())["results"][0]["decision"]
            self.assertEqual(res["tier"], "fast")
