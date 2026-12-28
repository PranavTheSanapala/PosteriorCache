"""Record the demo workload request by request, for the log shown on the website.

Sends ``softmaxx-demo``'s 200 support questions through the real gateway in
front of the mock model at full time scale (~30 s) and writes one row per
request to ``docs/demo-log.js``, a module the page imports: what was asked, how
the gateway answered (its ``X-Softmaxx`` header), how long it took and what it
billed or saved.

Usage: python benchmarks/record_demo.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from softmaxx.demo import demo_workload, local_client

OUT = Path(__file__).resolve().parent.parent / "docs" / "demo-log.js"


def tokens(response, kind: str) -> int | None:
    value = response.headers.get(f"x-softmaxx-{kind}-tokens")
    return None if value is None else int(value)


def record() -> dict:
    rows = []
    with local_client(time_scale=1.0) as client:
        for req in demo_workload():
            start = time.perf_counter()
            r = client.post("/v1/chat/completions", json=req.body)
            r.raise_for_status()
            rows.append(
                {
                    "q": req.body["messages"][-1]["content"],
                    "how": r.headers["x-softmaxx"],
                    "ms": round((time.perf_counter() - start) * 1000, 1),
                    "stream": bool(req.body.get("stream")),
                    # Streams report usage in their last chunk, not in a header.
                    "billed": tokens(r, "billed"),
                    "saved": tokens(r, "saved"),
                }
            )
        gateway = client.get("/stats").json()["gateway"]
    return {
        "requests": len(rows),
        "backend_calls": gateway["backend_calls"],
        "saved_tokens": gateway["saved_tokens"],
        "rows": rows,
    }


def main() -> None:
    log = record()
    rows = ",\n".join("  " + json.dumps(r) for r in log.pop("rows"))
    body = json.dumps(log)[:-1] + ', "rows": [\n' + rows + "\n]}"
    OUT.write_text(f"// Written by benchmarks/record_demo.py.\nexport default {body};\n", encoding="utf-8")
    print(f"{log} -> {OUT}")


if __name__ == "__main__":
    main()
