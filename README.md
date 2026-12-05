# Threads

**An OS-inspired Rust concurrency runtime for heterogeneous LLM coding swarms.**

Unconstrained, chatty multi-agent loops burn tokens, drift off-spec, and silently hand over broken code. **Threads** replaces agent chatter with **OS primitives** (DAG barriers, semaphores, deadlock-free file locks), **smart-contract commit gates** (unit tests + empirical Big-O time/space complexity checks), and one strict rule for smaller local models:

> **Don't do something you can't do.**

Use a frontier model as the **Architect** to emit tight typed contracts, then run parallel worker threads on the **idle RAM/VRAM already sitting in your Mac (M2/M3/M4) or gaming PC (RTX 4060–4090)** for \$0 — with automatic calibration, atomic rollback, and fallback recall so broken code never touches your repo.

---

## Architecture

```text
Big Model (Architect)
   │  emits typed SwarmPlan (contracts, RW/RO leases, tests, Big-O budgets)
   ▼
Threads Rust Kernel (Semaphore + DAG Barriers + Weak Per-File RwLocks)
   ├── Stage 1: Pre-Flight & Calibrated ModelProfile (0-shot skip for out-of-tier jobs)
   ├── Parallel Worker Threads (local Qwen2.5-Coder 7B/14B via Ollama/vLLM in raw fenced mode)
   ├── Stage 2: Isolated Staging Dir (RAII Drop) + RO Test Protection + Anti-BS Static Scan
   ├── Stage 3: Visible/Held-Out Tests + Empirical Time/Space Big-O Gate + Timeout Reaping
   └── Atomic Commit (sorted RwLock) OR Atomic Rollback + Automatic Fallback Recall
```

### Key Features
* **Natural-Habitat Code Output (`output_format: "fenced"` default):** Never forces 7B–14B coding models into double-escaped JSON strings unless explicitly opted in.
* **Transactional File Leases:** `read_only_files` (tests/contracts) are strictly immutable; `owned_files` commit atomically under deadlock-free sorted `RwLock`s (never held during LLM inference).
* **Zero-BS Commit Gate:** Deterministically rejects `todo!()`, `unimplemented!()`, `NotImplementedError`, bare Python `pass` stubs, `# type: ignore` / `@ts-ignore`, and infinite loops (explicit child kill + OS reap).
* **Empirical Time & Space Complexity Gate:** 2-point power-law scaling probe (`N_small -> N_large`) enforces both `max` bounds (catching $O(N^2)$ blowups) and optional `min` bounds (catching $O(1)$ hardcoded cheats).
* **Per-Model Calibration (`threads calibrate`):** 6-task stratified ladder learns each local model's real Tier 1/2/3 pass rates and `min_retry_assertion_ratio` automatically — no hardcoded magic numbers.
* **Leak-Audited:** Weak-referenced lock table (0 idle bytes), bounded capability ledger (max 1,024 entries), RAII staging cleanup, and reaped child processes.
* **Multi-Language Ready:** Single compiled Rust binary + stdio MCP server (`threads mcp`) + zero-dependency **Python** and **TypeScript** SDKs.

---

## Real Hardware Benchmarks (Colab Tesla T4 15 GB)

Evaluated on real GPU hardware with `Ollama` continuous batching against our 6-task Tier 1/2/3 calibration ladder and 8 heavyweight exercises from `Aider-AI/polyglot-benchmark`:

| Benchmark / Model | Concurrency | Result | Key Systems Metric |
| :--- | :---: | :--- | :--- |
| **Calibration Ladder** (`qwen2.5-coder:14b`) | 2-way parallel | **4/6 (67%) committed locally** (`100%` Tier 1, `50%` Tier 2, `50%` Tier 3) | `72.1s` total; learned `min_retry_assertion_ratio = 0.50` |
| **Aider Polyglot Hard (8 tasks)** (`qwen2.5-coder:7b`) | 4-way parallel | `0/8` committed (`react` 13/14, `poker` 26/37) | **`3.58x` concurrency speedup** (`102.1s` vs `200.5s` seq), **0 corrupted commits** |
| **Aider Polyglot Hard (8 tasks)** (`qwen2.5-coder:14b` + profile) | 2-way parallel | `0/8` committed (`dominoes` 10/13, `react` 11/14, `poker` 25/37) | **`1.98x` speedup**, **3/8 hopeless jobs cut in 1 shot** by calibrated floor, **0 empty-file BS** |

### Local Hardware Sizing (Put Idle RAM/VRAM to Work)

| Local Worker (Q4_K_M) | Memory Needed | Runs Smoothly On | Typical Speed |
| :--- | :---: | :--- | :---: |
| **Qwen2.5-Coder 7B** | ~7.5–8 GB | 16 GB Apple Silicon Mac / RTX 4060 (8 GB) | 20–80 tok/s |
| **Qwen2.5-Coder 14B** | ~11–14 GB | 24 GB+ Mac / RTX 4070–4090 (12–24 GB) | 25–140 tok/s |

---

## Quick Start

```bash
# Build & run all unit + leak-audit tests
cargo test
cargo build --release

# Built-in Zero-BS + Empirical Complexity demo
./target/release/threads bench

# Calibrate your local Ollama/vLLM model once (~60s)
./target/release/threads calibrate http://localhost:11434/v1/chat/completions qwen2.5-coder:14b profile.json

# Run a contract swarm with calibrated profile + optional Big-Model fallback
./target/release/threads run plan.json http://localhost:11434/v1/chat/completions qwen2.5-coder:14b \
  --profile profile.json --fallback-model gpt-4o

# Expose as a stdio MCP server (`run_contract_swarm` tool)
./target/release/threads mcp http://localhost:11434/v1/chat/completions qwen2.5-coder:14b
```

### Python SDK (`sdk/python`)
```python
from threads_sdk import Swarm, Job, PerfBudget

swarm = Swarm("feature_build", workspace_dir=".", max_workers=4)
swarm.add_job(Job(
    id="lru_cache",
    task_type="stateful",
    owned_files=["lru.py"],
    read_only_files=["test_lru.py"],
    prompt="Implement LRUCache(capacity) with O(1) get/put.",
    visible_test_cmd="python3 -m unittest test_lru.py",
    perf_budget=PerfBudget(max_time_ms=2000, max_time_complexity="O1"),
))
report = swarm.run(model="qwen2.5-coder:14b")
```

### TypeScript SDK (`sdk/typescript`)
```ts
import { runSwarm } from "./sdk/typescript/index.ts";

const report = await runSwarm({
  name: "feature_build",
  max_workers: 4,
  workspace_dir: ".",
  jobs: [{ id: "dto", task_type: "dto", owned_files: ["dto.ts"], prompt: "..." }],
});
```

## License
MIT
