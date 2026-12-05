import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

export type ComplexityClass = "O1" | "ON" | "ONLogN" | "ON2OrWorse";
export type OutputFormat = "fenced" | "json";

export interface PerfBudget {
  max_time_ms: number;
  max_mem_kb?: number | null;
  scaling_cmd?: string | null;
  n_small: number;
  n_large: number;
  min_time_complexity?: ComplexityClass | null;
  max_time_complexity: ComplexityClass;
  min_space_complexity?: ComplexityClass | null;
  max_space_complexity?: ComplexityClass | null;
}

export interface JobSpec {
  id: string;
  task_type: string;
  owned_files: string[];
  prompt: string;
  depends_on?: string[];
  high_risk?: boolean;
  read_only_files?: string[];
  visible_test_cmd?: string | null;
  held_out_test_cmd?: string | null;
  perf_budget?: PerfBudget | null;
  max_retries?: number;
}

export interface SwarmPlan {
  name: string;
  max_workers: number;
  workspace_dir: string;
  output_format?: OutputFormat;
  jobs: JobSpec[];
}

export interface SwarmReport {
  plan_name: string;
  total_wall_ms: number;
  sum_job_ms: number;
  parallelism_speedup: number;
  committed: number;
  escalated: number;
  total_tokens: number;
  traces: Array<{
    job_id: string;
    task_type: string;
    start_ms: number;
    end_ms: number;
    lock_wait_ms: number;
    attempts: number;
    tokens_used: number;
    min_decile_logprob: number | null;
    outcome: "Committed" | { Escalated: { reason: string } };
  }>;
}

export interface RunOptions {
  endpoint?: string;
  model?: string;
  apiKey?: string;
  binaryPath?: string;
}

/** Run a typed SwarmPlan via the compiled Rust `threads` binary and return parsed JSON report. */
export async function runSwarm(plan: SwarmPlan, opts: RunOptions = {}): Promise<SwarmReport> {
  const binary = opts.binaryPath ?? "threads";
  const endpoint = opts.endpoint ?? "http://localhost:11434/v1/chat/completions";
  const model = opts.model ?? "qwen2.5-coder:7b";

  const dir = await mkdtemp(join(tmpdir(), "threads-ts-"));
  const planPath = join(dir, "plan.json");
  await writeFile(planPath, JSON.stringify({ output_format: "fenced", ...plan }, null, 2), "utf8");

  try {
    const env = { ...process.env };
    if (opts.apiKey) env.THREADS_API_KEY = opts.apiKey;
    const { stdout } = await execFileAsync(binary, ["run", planPath, endpoint, model, "--json"], {
      env,
      maxBuffer: 16 * 1024 * 1024,
    });
    return JSON.parse(stdout) as SwarmReport;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}
