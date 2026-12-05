# Threads

[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Edition_2024-f97316.svg)](Cargo.toml)
[![Tests](https://img.shields.io/badge/Tests-9%2F9_Passing-22c55e.svg)](#quick-start)
[![Leak Audit](https://img.shields.io/badge/Leak_Audit-0_Leaks-22c55e.svg)](#systems-guarantees)
[![Mode](https://img.shields.io/badge/Mode-Non--Agentic_Contracts-ef4444.svg)](#system-architecture)
[![MCP](https://img.shields.io/badge/MCP-Stdio_Server-0ea5e9.svg)](#5-expose-as-a-stdio-mcp-server)
[![SDKs](https://img.shields.io/badge/SDKs-Python_%7C_TypeScript-8b5cf6.svg)](#sdk-usage)

**An OS-inspired, non-agentic Rust concurrency runtime for contract-based local + frontier coding swarms.**

> **Engineering Write-Up:** [prathamsolanki.space/notes/threads](https://prathamsolanki.space/notes/threads/)  
> **Core Rule:** *Don't do something you can't do.*

Threads replaces chatty, unconstrained multi-agent loops with **deterministic OS concurrency primitives** (DAG barriers, semaphores, deadlock-free file locks), **transactional smart-contract commit gates** (unit tests + empirical Big-O time/space complexity checks), and **per-model calibration**.

A frontier model acts as the **Architect** (emitting typed contracts, read-only tests, owned file leases, and performance budgets). Parallel local worker threads (`Qwen2.5-Coder 7B/14B` on your idle Mac Unified Memory or RTX VRAM) implement contracts for **\$0**. Every diff must pass the Rust Kernel Commit Gate in an isolated staging directory to commit atomically; any failure triggers an atomic rollback and optional fallback recall to the frontier model.

---

## Verified Outcomes (Real Hardware — Single Tesla T4 15 GB)

Every number below was measured live on a single Tesla T4 GPU running `Ollama` continuous batching against our 6-task Tier 1/2/3 calibration ladder and 8 heavyweight exercises from `Aider-AI/polyglot-benchmark`:

| Metric | Measured Result | Conditions |
| :--- | :--- | :--- |
| **Local Offload Rate (Bounded Contracts)** | **67% (4/6 committed locally for \$0)** | `qwen2.5-coder:14b` on Tier 1 (`100%`), Tier 2 (`50%`), Tier 3 (`50%`) calibration ladder (`72.1s` total) |
| **Real GPU Parallel Speedup** | **1.98x (`max_workers=2`) to 3.58x (`max_workers=4`)** | `Sum(Jobs) = 365.5s` compressed to `102.1s` wall-clock on 7B (`200.5s` sequential); `474.2s` → `239.3s` on 14B |
| **Zero-BS Repo Protection** | **0 corrupted commits (100% catch rate)** | 8/8 incomplete heavyweight Polyglot outputs blocked (`react` 13/14, `poker` 26/37, `dominoes` 10/13, plus 1-shot empty-file BS catches) |
| **Calibrated Retry Cutoff** | **3/8 hopeless retries eliminated in 1 shot** | `threads calibrate` empirically learned `min_retry_assertion_ratio = 0.50` for 14B; cut `bowling` (35%), `sgf_parsing` (26%), `book_store` (15%) at `att=1` |
| **Lock Contention & Leak Audit** | **0 ms lock wait, 0 leaked locks, 0 leaked staging dirs** | 100-job 25-wave stress audit + 2,500-key ledger cap + infinite-loop process kill/reap (`cargo test`: **9/9 passing**, `clippy -D warnings`: **0 warnings**) |

---

## System Architecture

```text
Big Model (Architect)
  │  SwarmPlan JSON (DAG, RW owned_files, RO read_only_files, tests, PerfBudget)
  ▼
ThreadKernel (src/scheduler.rs)
  ├── Static DAG Validation (Kahn's algorithm: rejects cycles & missing deps upfront)
  ├── Concurrency Control (tokio::sync::Semaphore matched to GPU batch slots)
  ├── Stage 1 — Pre-Flight & Calibrated ModelProfile (0-shot skip for out-of-tier / high-risk jobs)
  ├── Worker Execution (src/worker.rs — raw fenced blocks by default, optional logprobs extraction)
  ├── Stage 2 — Isolated RAII Staging Dir + RO Lease Enforcement + <5ms Anti-BS Static Scanner
  ├── Stage 3 — Visible/Held-Out Tests + Timeout Kill/Reap + Empirical Time/Space Big-O Probe
  └── Transactional Outcome:
        ├── PASS -> Atomic commit under canonical sorted Weak<RwLock<()>> (src/locks.rs)
        └── FAIL -> Atomic StagingGuard rollback + error-kind triage (1 retry vs 0-retry escalate)
                    -> Optional automatic fallback recall (--fallback-model)
```

### Systems Guarantees

1. **Lock-Free Inference, Deadlock-Free Commits (`src/locks.rs`):**
   * File locks are **never** held during LLM inference.
   * Commits acquire per-file `tokio::sync::RwLock`s in canonical sorted path order (provably deadlock-free).
   * Lock table stores `Weak<RwLock<()>>` with opportunistic pruning so idle file entries take **0 bytes** in long-running MCP daemon mode.
   * `validate_lease()` rejects `..` traversal, absolute paths, writes to `read_only_files`, and writes outside `owned_files` with 0 retries.
2. **Zero-Leak Isolation & Process Reaping (`src/scheduler.rs`, `src/gate.rs`):**
   * Each thread stages into `.threads_stage/<job_id>_<atomic_seq>` guarded by an RAII `StagingGuard` (`Drop`).
   * Test commands run with `kill_on_drop(true)` and an explicit timeout; on expiry, Threads calls `child.kill().await` + `child.wait().await` to reap the OS process and release directory handles before cleanup (fixing a real Windows `ERROR_SHARING_VIOLATION` race caught by our leak audit).
   * `CapabilityLedger` is hard-bounded to `1,024` entries (evicting lowest-sample keys).
3. **3-Stage Zero-BS & Empirical Complexity Gate (`src/gate.rs`):**
   * **Anti-BS Static Scanner (<5 ms):** Deterministically rejects `todo!()`, `unimplemented!()`, `NotImplementedError`, bare Python `pass` bodies, `# type: ignore`, `@ts-ignore`, `@ts-nocheck`, `eslint-disable`, and empty files.
   * **Empirical Time & Space Big-O Probe:** Runs `scaling_cmd` at `THREADS_SCALE_N = n_small` and `n_large`, computes the power-law exponent:
     $$\alpha = \frac{\ln(v_2 / v_1)}{\ln(N_2 / N_1)}$$
     Classifies `O(1)` ($\alpha < 0.25$), `O(N)` ($\le 1.15$), `O(N \log N)` ($\le 1.55$), and `O(N^2)+` ($> 1.55$). Enforces `max_time_complexity` / `max_space_complexity` (catching brute-force blowups) and optional `min_*` bounds (catching $O(1)$ hardcoded cheats). Supports in-process `THREADS_TIME_MS=` and `THREADS_MEM_KB=` instrumentation to eliminate shell startup noise.
   * **Error-Kind Split + Calibrated Retry Floor:** Distinguishes single-point crashes (`SyntaxError`, `IndentationError`, `NameError`, `TypeError`) which always warrant 1 cheap retry even at 0% pass, from semantic `AssertionError` failures which are gated by the model's calibrated `min_retry_assertion_ratio`.
4. **Natural-Habitat Code Generation (`output_format: "fenced"`):**
   * Coding models emit raw fenced code blocks (`FILE: <path>\n```lang\n...\n````) by default instead of double-escaped JSON strings. `output_format: "json"` remains opt-in for models with strong native JSON mode.

---

## Real Hardware Lessons (Why These Specific Mechanisms Exist)

Testing live on Colab T4 exposed three failure modes that never appear in mocks:
1. **JSON-Mode Escaping Tax:** Requiring `response_format: json_object` on `qwen2.5-coder:7b` caused broken escapes and indentation errors inside multi-line Python strings. Moving to `output_format: "fenced"` eliminated this class of syntax failures.
2. **Abstention Inflation on Retry:** Rewarding `ABSTAIN` on Attempt #2 caused `qwen2.5-coder:7b` to give up on 8/8 retries even after diagnosing the exact 1-line fix. Disabling `ABSTAIN` on retry and injecting Attempt #1's code + the tail (last 1,200 chars) of the traceback jumped `react` to `13/14` and `poker` to `26/37`.
3. **Model Tier vs. Task Scope:** Even 32B models only score `16.4%` solo on Aider Polyglot Hard. On realistic bounded contracts (Tier 1–3 calibration ladder), `qwen2.5-coder:14b` commits **67%** locally for \$0; on frontier-only monolithic puzzles, the calibrated profile cuts hopeless retries in 1 shot and cleanly escalates to the Big Model.

---

## Local Hardware Sizing (Put Idle RAM/VRAM to Work)

| Local Worker (`Q4_K_M`) | Total Memory (Weights + KV) | Target Hardware | Typical Speed |
| :--- | :---: | :--- | :---: |
| **Qwen2.5-Coder 7B** | ~7.5 – 8 GB | 16 GB Apple Silicon Mac / RTX 4060 (8 GB) | 20 – 80 tok/s |
| **Qwen2.5-Coder 14B** | ~11 – 14 GB | 24 GB+ Mac / RTX 4070–4090 (12–24 GB) | 25 – 140 tok/s |

---

## Module Map

| Path | Purpose |
| :--- | :--- |
| `src/contract.rs` | `SwarmPlan`, `OutputFormat`, `JobSpec`, `PerfBudget`, `ComplexityClass`, `WorkerOutput`, `SwarmReport` |
| `src/locks.rs` | `FileLockManager` (RW/RO lease checks, canonical sorted `Weak<RwLock<()>>` commits) |
| `src/gate.rs` | Pre-flight check, `CapabilityLedger`, Anti-BS scanner, timeout reaping, Big-O estimator, error-kind triage |
| `src/calibrate.rs` | 6-task stratified Tier 1/2/3 calibration ladder & `ModelProfile` persistence |
| `src/worker.rs` | `WorkerBackend` trait, `OpenAiCompatWorker` (Ollama/vLLM/SGLang + logprobs), `ScriptedWorker` |
| `src/scheduler.rs` | `ThreadKernel` DAG scheduler, `StagingGuard` RAII isolation, automatic fallback recall |
| `src/mcp.rs` | Zero-dependency JSON-RPC 2.0 stdio MCP server (`run_contract_swarm`) |
| `sdk/python/` | Zero-dependency Python SDK (`Swarm`, `Job`, `PerfBudget`) over `threads run --json` |
| `sdk/typescript/` | Zero-dependency TypeScript SDK (`runSwarm`) over `threads run --json` |
| `benchmarks/` | Cached baselines (`aider_polyglot_leaderboard.yml`, `bigcodebench_baselines.json`, `agentic_framework_baselines.json`) + Colab T4 scripts |

---

## Quick Start

### 1. Build & Run Leak-Audit Test Suite
```bash
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

### 2. Run Built-In Zero-BS + Empirical Complexity Demo
```bash
./target/release/threads bench
```

### 3. Calibrate Your Local Model (~60s, Run Once)
```bash
./target/release/threads calibrate \
  http://localhost:11434/v1/chat/completions \
  qwen2.5-coder:14b \
  qwen14b_profile.json
```

### 4. Execute a Contract Swarm (With Calibrated Profile + Big-Model Fallback)
```bash
./target/release/threads run plan.json \
  http://localhost:11434/v1/chat/completions \
  qwen2.5-coder:14b \
  --profile qwen14b_profile.json \
  --fallback-model gpt-4o \
  --json
```
*(Set `THREADS_FALLBACK_ENDPOINT` and `THREADS_FALLBACK_API_KEY` when your fallback model is hosted on a different endpoint than your local worker.)*

### 5. Expose as a Stdio MCP Server
```bash
./target/release/threads mcp http://localhost:11434/v1/chat/completions qwen2.5-coder:14b
```

---

## SDK Usage

### Python (`sdk/python`, Zero Dependencies)
```python
from threads_sdk import Swarm, Job, PerfBudget

swarm = Swarm("feature_build", workspace_dir=".", max_workers=4)
swarm.add_job(Job(
    id="lru_cache",
    task_type="tier2_stateful",
    owned_files=["lru.py"],
    read_only_files=["test_lru.py"],
    prompt="Implement LRUCache(capacity) with O(1) get/put.",
    visible_test_cmd="python3 -m unittest test_lru.py",
    perf_budget=PerfBudget(max_time_ms=2000, max_time_complexity="O1"),
))
report = swarm.run(model="qwen2.5-coder:14b")
```

### TypeScript (`sdk/typescript`, Zero Dependencies)
```ts
import { runSwarm } from "./sdk/typescript/index.ts";

const report = await runSwarm({
  name: "feature_build",
  max_workers: 4,
  workspace_dir: ".",
  jobs: [{ id: "dto", task_type: "dto", owned_files: ["dto.ts"], prompt: "..." }],
});
```

---

## License
MIT — see [LICENSE](LICENSE).
