"""Zero-dependency Python SDK for the Threads Rust concurrency runtime."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ComplexityClass = Literal["O1", "ON", "ONLogN", "ON2OrWorse"]
OutputFormat = Literal["fenced", "json"]


@dataclass
class PerfBudget:
    max_time_ms: int = 5000
    max_mem_kb: int | None = None
    scaling_cmd: str | None = None
    n_small: int = 100
    n_large: int = 1000
    min_time_complexity: ComplexityClass | None = None
    max_time_complexity: ComplexityClass = "ONLogN"
    min_space_complexity: ComplexityClass | None = None
    max_space_complexity: ComplexityClass | None = None


@dataclass
class Job:
    id: str
    task_type: str
    owned_files: list[str]
    prompt: str
    depends_on: list[str] = field(default_factory=list)
    high_risk: bool = False
    read_only_files: list[str] = field(default_factory=list)
    visible_test_cmd: str | None = None
    held_out_test_cmd: str | None = None
    perf_budget: PerfBudget | None = None
    max_retries: int = 1


class Swarm:
    """Declarative DAG builder that delegates execution to the compiled Rust `threads` binary."""

    def __init__(
        self,
        name: str,
        workspace_dir: str = ".",
        max_workers: int = 4,
        output_format: OutputFormat = "fenced",
        binary_path: str | None = None,
    ) -> None:
        self.name = name
        self.workspace_dir = os.path.abspath(workspace_dir)
        self.max_workers = max_workers
        self.output_format = output_format
        self.jobs: list[Job] = []
        self._binary = binary_path

    def add_job(self, job: Job) -> Swarm:
        self.jobs.append(job)
        return self

    def to_plan_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_workers": self.max_workers,
            "workspace_dir": self.workspace_dir,
            "output_format": self.output_format,
            "jobs": [asdict(j) for j in self.jobs],
        }

    def _resolve_binary(self) -> str:
        if self._binary:
            return self._binary
        found = shutil.which("threads")
        if found:
            return found
        # Fallback to local repo target builds when developing in-tree.
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        exe = "threads.exe" if os.name == "nt" else "threads"
        for profile in ("release", "debug"):
            cand = os.path.join(repo_root, "target", profile, exe)
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError("Could not locate `threads` binary. Build with `cargo build --release` or pass binary_path.")

    def run(
        self,
        endpoint: str = "http://localhost:11434/v1/chat/completions",
        model: str = "qwen2.5-coder:7b",
        api_key: str | None = None,
    ) -> dict[str, Any]:
        binary = self._resolve_binary()
        env = os.environ.copy()
        if api_key:
            env["THREADS_API_KEY"] = api_key

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(self.to_plan_dict(), f, indent=2)
            plan_path = f.name

        try:
            proc = subprocess.run(
                [binary, "run", plan_path, endpoint, model, "--json"],
                env=env,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"threads exited {proc.returncode}: {proc.stderr.strip()}")
            return json.loads(proc.stdout)
        finally:
            try:
                os.remove(plan_path)
            except OSError:
                pass


if __name__ == "__main__":
    # Tripwire self-check: verifies plan serialization and Rust binary resolution.
    s = Swarm("sdk_check", max_workers=4).add_job(
        Job(
            id="j1",
            task_type="dto",
            owned_files=["a.py"],
            read_only_files=["test_a.py"],
            prompt="Implement add(a, b)",
            perf_budget=PerfBudget(max_time_ms=2000, max_time_complexity="O1"),
        )
    )
    plan = s.to_plan_dict()
    assert plan["output_format"] == "fenced"
    assert plan["jobs"][0]["perf_budget"]["max_time_complexity"] == "O1"
    bin_path = s._resolve_binary()
    assert os.path.exists(bin_path)
    print(f"ok (resolved binary: {bin_path})")
