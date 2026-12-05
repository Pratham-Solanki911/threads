import subprocess, os, time

def run_live(cmd):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise RuntimeError(f"Failed ({r.returncode}): {cmd}")

run_live("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
if subprocess.run("which ollama", shell=True).returncode != 0:
    run_live("apt-get update -qq && apt-get install -y -qq zstd pciutils")
    run_live("curl -fsSL https://ollama.com/install.sh | sh")

if subprocess.run("curl -sf http://127.0.0.1:11434/api/tags >/dev/null", shell=True).returncode != 0:
    env = os.environ.copy()
    # 14B Q4_K_M (~9GB) + 2 parallel KV caches fits cleanly inside 15GB Tesla T4 VRAM.
    env["OLLAMA_NUM_PARALLEL"] = "2"
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    log = open("/tmp/ollama.log", "a")
    subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(15):
        if subprocess.run("curl -sf http://127.0.0.1:11434/api/tags >/dev/null", shell=True).returncode == 0:
            break
        time.sleep(1)

out = subprocess.run("ollama list", shell=True, capture_output=True, text=True).stdout
if "qwen2.5-coder:14b" not in out:
    run_live("ollama pull qwen2.5-coder:14b")

if subprocess.run("test -x /root/.cargo/bin/cargo || which cargo", shell=True).returncode != 0:
    run_live("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")

print("COLAB_14B_READY", flush=True)
