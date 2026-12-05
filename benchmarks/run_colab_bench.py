"""Runs on Colab T4 VM: compiles Threads --release, calibrates qwen2.5-coder:14b on the 6-task
ladder to derive its ModelProfile, then runs the 8 heavyweight Aider Polyglot tasks in parallel
using the calibrated profile."""

import json
import os
import shutil
import subprocess
import time

ENV = os.environ.copy()
ENV["PATH"] = "/root/.cargo/bin:" + ENV.get("PATH", "")
MODEL = "qwen2.5-coder:14b"
ENDPOINT = "http://localhost:11434/v1/chat/completions"

def sh(cmd, cwd=None, check=True):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=ENV, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if r.stderr:
        print(r.stderr.strip(), flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Failed ({r.returncode}): {cmd}")
    return r

# 1. Extract & build Threads --release
sh("mkdir -p /content/threads_run && tar -xzf /content/threads_bundle.tar.gz -C /content/threads_run")
sh("cargo build --release", cwd="/content/threads_run/threads_src")
BIN = "/content/threads_run/threads_src/target/release/threads"

# 2. Warm up 14B in T4 VRAM
sh(f"""curl -sf {ENDPOINT} -H 'Content-Type: application/json' -d '{{"model":"{MODEL}","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}]}}' | head -c 160""")

# 3. Run Calibration Ladder first -> produces data-driven ModelProfile!
print("\n>>> STEP 1: CALIBRATING qwen2.5-coder:14b (6-task Tier 1/2/3 ladder) <<<", flush=True)
PROFILE = "/content/threads_run/qwen14b_profile.json"
t_cal = time.time()
sh(f"{BIN} calibrate {ENDPOINT} {MODEL} {PROFILE}")
print(f"Calibration finished in {time.time() - t_cal:.1f}s", flush=True)

# 4. Run 8 heavyweight Aider Polyglot tasks in 2-way parallel using the calibrated profile!
with open("/content/threads_run/plan_polyglot_hard.json", "r", encoding="utf-8") as f:
    plan = json.load(f)

ws = "/content/threads_ws_14b"
shutil.rmtree(ws, ignore_errors=True)
os.makedirs(ws, exist_ok=True)
for tf in os.listdir("/content/threads_run/polyglot_tests"):
    shutil.copy2(f"/content/threads_run/polyglot_tests/{tf}", f"{ws}/{tf}")

plan["name"] = "polyglot_hard_qwen14b_par2"
plan["max_workers"] = 2
plan["workspace_dir"] = ws
plan_path = "/content/threads_run/plan_14b.json"
with open(plan_path, "w", encoding="utf-8") as f:
    json.dump(plan, f, indent=2)

print("\n>>> STEP 2: RUNNING 8 HEAVYWEIGHT AIDER POLYGLOT TASKS (qwen2.5-coder:14b, max_workers=2) <<<", flush=True)
t0 = time.time()
sh(f"{BIN} run {plan_path} {ENDPOINT} {MODEL} --profile {PROFILE}", check=False)
wall = time.time() - t0
print(f"\nTOTAL 14B WALL TIME: {wall:.1f}s", flush=True)
