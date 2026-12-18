"""CLI entrypoint for llm-router-complexity-classifier."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import RouterError, RouterPolicy, route_batch


def _demo_items() -> List[Dict[str, Any]]:
    return [
        {"id": "simple-def", "prompt": "What HTTP status code does a successful DELETE return?"},
        {
            "id": "medium-sql",
            "prompt": "Write a SQL query using SELECT and JOIN to aggregate daily active users by region, and explain index choices.",
        },
        {
            "id": "hard-race",
            "prompt": (
                "Refactor `engine/scheduler.py` and `engine/kv_pool.py` to eliminate a subtle race condition "
                "and deadlock under async concurrent batches:\n"
                "1. Preserve backward-compatible API signatures\n"
                "2. Must remain thread-safe and idempotent\n"
                "3. Verify O(1) lookup complexity"
            ),
        },
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-router-complexity-classifier",
        description="Route developer prompts across fast, balanced, and frontier LLM tiers.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in complexity routing examples")
    parser.add_argument("--input", type=str, help="Path to JSON file containing {prompts: [{id, prompt, latency_sla_ms?}]} or {prompt}")
    parser.add_argument("--latency-sla-ms", type=int, default=None, help="Global latency SLA cap in milliseconds")
    args = parser.parse_args(argv)

    policy = RouterPolicy(latency_sla_ms=args.latency_sla_ms)

    if args.demo:
        results = route_batch(_demo_items(), policy=policy)
        print(json.dumps({"demo": True, "results": results}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        items = data["prompts"] if "prompts" in data else [{"id": "single", "prompt": data["prompt"], "latency_sla_ms": data.get("latency_sla_ms")}]
        results = route_batch(items, policy=policy)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, RouterError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps({"results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
