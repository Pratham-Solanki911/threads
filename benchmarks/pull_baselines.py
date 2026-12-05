"""Pulls and caches published benchmark baselines and real benchmark tasks locally
so we never have to re-run baseline models for comparisons."""

import json
import os
import sys
import urllib.request

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STDLIB = set(getattr(sys, "stdlib_module_names", set()))


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "threads-bench/0.1"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pull_bigcodebench_baselines() -> list[dict]:
    rows = []
    for off in range(0, 500, 100):
        u = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=bigcode/bigcodebench-results&config=default&split=train&offset={off}&length=100"
        )
        d = fetch_json(u)
        batch = [r["row"] for r in d.get("rows", [])]
        rows.extend(batch)
        if len(batch) < 100:
            break

    out_path = os.path.join(OUT_DIR, "bigcodebench_baselines.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def pull_bigcodebench_stdlib_tasks(target_count: int = 12) -> list[dict]:
    """Pull real BigCodeBench v0.1.4 tasks that only use Python stdlib so they run
    cleanly anywhere with zero extra pip installs."""
    selected = []
    for off in range(0, 400, 100):
        u = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=bigcode/bigcodebench&config=default&split=v0.1.4&offset={off}&length=100"
        )
        d = fetch_json(u)
        for item in d.get("rows", []):
            row = item["row"]
            libs = row.get("libs") or []
            if isinstance(libs, str):
                try:
                    libs = json.loads(libs)
                except Exception:
                    libs = []
            # Keep only pure stdlib tasks (no matplotlib/django/flask/sklearn) for fast, deterministic execution.
            if libs and all(lib.split(".")[0] in STDLIB for lib in libs):
                selected.append(
                    {
                        "task_id": row["task_id"],
                        "entry_point": row["entry_point"],
                        "libs": libs,
                        "instruct_prompt": row["instruct_prompt"],
                        "code_prompt": row["code_prompt"],
                        "canonical_solution": row["canonical_solution"],
                        "test": row["test"],
                    }
                )
                if len(selected) >= target_count:
                    break
        if len(selected) >= target_count:
            break

    out_path = os.path.join(OUT_DIR, "bigcodebench_tasks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)
    return selected


def pull_humaneval_plus_tasks(target_count: int = 12) -> list[dict]:
    u = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=evalplus/humanevalplus&config=default&split=test&offset=0&length={target_count}"
    )
    d = fetch_json(u)
    tasks = []
    for item in d.get("rows", []):
        r = item["row"]
        tasks.append(
            {
                "task_id": r["task_id"],
                "entry_point": r["entry_point"],
                "prompt": r["prompt"],
                "canonical_solution": r["canonical_solution"],
                "test": r["test"],
            }
        )
    out_path = os.path.join(OUT_DIR, "humaneval_plus_tasks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
    return tasks


if __name__ == "__main__":
    baselines = pull_bigcodebench_baselines()
    print(f"Cached {len(baselines)} BigCodeBench leaderboard baselines.")

    targets = [
        "qwen2.5-coder-7b",
        "qwen2.5-coder-32b",
        "gpt-4o",
        "claude-3-5-sonnet",
        "deepseek-coder-v2",
        "o1-mini",
    ]
    print("\nKey Published BigCodeBench Baselines:")
    for r in baselines:
        m = (r.get("model") or "").lower()
        if any(t in m for t in targets):
            print(
                f"  {r['model']:<42} complete={str(r.get('complete')):<6} instruct={str(r.get('instruct')):<6} size={r.get('size')}"
            )

    bcb = pull_bigcodebench_stdlib_tasks(12)
    print(f"\nCached {len(bcb)} stdlib BigCodeBench tasks:")
    for t in bcb:
        print(f"  {t['task_id']:<18} libs={t['libs']}")

    hep = pull_humaneval_plus_tasks(12)
    print(f"\nCached {len(hep)} HumanEval+ tasks: {[t['task_id'] for t in hep]}")
