"""Bundles Threads Rust source, 8 official Aider Polyglot test files, and plan_polyglot_hard.json
into a single lightweight tar.gz for upload to Colab."""

import os
import tarfile

ROOT = r"d:\Threads"
OUT = os.path.join(ROOT, "benchmarks", "threads_bundle.tar.gz")

with tarfile.open(OUT, "w:gz") as tar:
    tar.add(os.path.join(ROOT, "Cargo.toml"), arcname="threads_src/Cargo.toml")
    for fname in os.listdir(os.path.join(ROOT, "src")):
        if fname.endswith(".rs"):
            tar.add(os.path.join(ROOT, "src", fname), arcname=f"threads_src/src/{fname}")
    tar.add(
        os.path.join(ROOT, "benchmarks", "plan_polyglot_hard.json"),
        arcname="plan_polyglot_hard.json",
    )
    poly_dir = os.path.join(ROOT, "benchmarks", "polyglot_hard")
    for ex in sorted(os.listdir(poly_dir)):
        ex_dir = os.path.join(poly_dir, ex)
        test_name = ex.replace("-", "_") + "_test.py"
        test_path = os.path.join(ex_dir, test_name)
        if os.path.exists(test_path):
            tar.add(test_path, arcname=f"polyglot_tests/{test_name}")

print(f"Created {OUT} ({os.path.getsize(OUT)} bytes)")
