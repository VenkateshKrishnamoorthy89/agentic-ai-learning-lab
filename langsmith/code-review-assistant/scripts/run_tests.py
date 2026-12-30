from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time

from dotenv import load_dotenv

from src.reviewer import build_code_review_chain


load_dotenv()

review_fn = build_code_review_chain()

TEST_CASES = [
    {
        "name": "security_eval",
        "context": "This is user input processing for a web endpoint.",
        "code": """def parse_user(expr: str):
    # user provides an expression
    return eval(expr)
""",
        "observability_focus": "security issues + trace inputs/outputs and response quality",
    },
    {
        "name": "performance_nested_loops",
        "context": "Data processing over a list of records.",
        "code": """def count_pairs(nums):
    c = 0
    for i in range(len(nums)):
        for j in range(len(nums)):
            if nums[i] < nums[j]:
                c += 1
    return c
""",
        "observability_focus": "latency + performance findings + response length",
    },
    {
        "name": "well_written",
        "context": "Utility function used in a batch job.",
        "code": """import logging

logger = logging.getLogger(__name__)

def safe_div(a: float, b: float) -> float:
    # Divide a by b and raise a ValueError if b is 0.
    if b == 0:
        logger.warning("Attempted division by zero")
        raise ValueError("b must not be 0")
    return a / b
""",
        "observability_focus": "quality baseline + ensure trace is successful",
    },
    {
        "name": "invalid_empty",
        "context": "Any",
        "code": "",
        "observability_focus": "validation error tracking",
    },
    {
        "name": "invalid_syntax",
        "context": "Any",
        "code": "def f(:\n    return 1",
        "observability_focus": "syntax validation error tracking",
    },
]


def main():
    results = []
    lengths = []
    latencies = []
    success = 0
    failure = 0

    common_metadata = {
        "runner": "scripts/run_tests.py",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }

    for tc in TEST_CASES:
        tags = ["testcase", tc["name"]]
        t0 = time.perf_counter()
        report, err = review_fn(
            tc["code"],
            context=tc["context"],
            metadata={**common_metadata, "testcase": tc["name"], "observability_focus": tc["observability_focus"]},
            tags=tags,
        )
        dt = time.perf_counter() - t0

        if err:
            failure += 1
            results.append({"name": tc["name"], "ok": False, "latency_s": dt, "error": err})
        else:
            success += 1
            s = report.model_dump_json()
            lengths.append(len(s))
            latencies.append(dt)
            results.append({"name": tc["name"], "ok": True, "latency_s": dt, "rating": report.rating_out_of_10, "issues": len(report.issues)})

    summary = {
        "total": len(TEST_CASES),
        "success": success,
        "failure": failure,
        "avg_latency_s": statistics.mean(latencies) if latencies else None,
        "avg_review_length_chars": statistics.mean(lengths) if lengths else None,
    }

    os.makedirs("artifacts", exist_ok=True)
    out = {"summary": summary, "results": results}
    with open("artifacts/test_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
