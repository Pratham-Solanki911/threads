use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Empirical Big-O tier inferred from running a scaling probe at N1 -> N2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ComplexityClass {
    O1,
    ON,
    ONLogN,
    ON2OrWorse,
}

impl std::fmt::Display for ComplexityClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ComplexityClass::O1 => write!(f, "O(1)"),
            ComplexityClass::ON => write!(f, "O(N)"),
            ComplexityClass::ONLogN => write!(f, "O(N log N)"),
            ComplexityClass::ON2OrWorse => write!(f, "O(N^2)+"),
        }
    }
}

/// Optional performance and asymptotic complexity constraints enforced by the Kernel Commit Gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfBudget {
    /// Hard wall-clock ceiling for the test command in milliseconds.
    pub max_time_ms: u64,
    /// Optional peak RSS/working-set ceiling in KB (measured on child process when supported).
    pub max_mem_kb: Option<u64>,
    /// Optional command run twice with `THREADS_SCALE_N=<n_small>` and `THREADS_SCALE_N=<n_large>`
    /// to empirically infer time & space Big-O classes.
    pub scaling_cmd: Option<String>,
    pub n_small: u64,
    pub n_large: u64,
    /// Optional minimum time complexity (e.g. catch O(1) hardcoded cheats on Omega(N) work).
    #[serde(default)]
    pub min_time_complexity: Option<ComplexityClass>,
    pub max_time_complexity: ComplexityClass,
    /// Optional minimum/maximum space complexity (requires harness emitting `THREADS_MEM_KB=<n>`).
    #[serde(default)]
    pub min_space_complexity: Option<ComplexityClass>,
    #[serde(default)]
    pub max_space_complexity: Option<ComplexityClass>,
}

/// A single bounded coding contract assigned to a thread in the swarm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSpec {
    pub id: String,
    /// Upstream job IDs that must COMMIT before this job can start (DAG barrier).
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Category tag used by the online capability ledger (e.g. "crud_endpoint", "algorithm", "async_lock").
    pub task_type: String,
    /// Optional difficulty tier (1=Easy, 2=Medium, 3=Hard) matched against calibrated ModelProfile.
    #[serde(default)]
    pub difficulty_tier: Option<u8>,
    /// High-risk flag set by the Architect (or heuristic) to skip small worker directly.
    #[serde(default)]
    pub high_risk: bool,
    /// Files this worker thread is allowed to create/modify (RW lease).
    pub owned_files: Vec<String>,
    /// Immutable contract/type/test files (RO — any attempted edit triggers immediate BS escalation).
    #[serde(default)]
    pub read_only_files: Vec<String>,
    /// Focused specification + interface stub for the worker.
    pub prompt: String,
    /// Minor testcases visible to the worker for self-check.
    pub visible_test_cmd: Option<String>,
    /// Held-out / edge-case tests kept hidden from the worker, run ONLY by the Kernel Commit Gate.
    pub held_out_test_cmd: Option<String>,
    /// Optional time/space/Big-O budget enforced at commit time.
    pub perf_budget: Option<PerfBudget>,
    /// Max retries for minor local glitches (default 1; BS / total failures always get 0 retries).
    #[serde(default = "default_max_retries")]
    pub max_retries: u8,
}

fn default_max_retries() -> u8 {
    1
}

/// Controls how worker models emit code: `Fenced` (default — natural code-block habitat for
/// coding models, no forced JSON escaping) or `Json` (only for models with strong native JSON mode).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputFormat {
    #[default]
    Fenced,
    Json,
}

/// Top-level plan emitted by the Big Model (Architect) and executed by the Threads kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmPlan {
    pub name: String,
    /// Max concurrent worker threads (Semaphore capacity — match to GPU batch slots / API RPM).
    pub max_workers: usize,
    /// Workspace root where committed files are written.
    pub workspace_dir: String,
    /// Worker output format (defaults to `fenced` so coding models stay in their natural habitat).
    #[serde(default)]
    pub output_format: OutputFormat,
    pub jobs: Vec<JobSpec>,
}

/// Candidate output returned by a worker thread (never written directly to workspace).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerOutput {
    /// Proposed file contents keyed by relative path.
    Candidate {
        files: HashMap<String, String>,
        /// Optional worst-decile token logprob (closer to 0.0 = more confident; e.g. -2.5 = guessing).
        min_decile_logprob: Option<f64>,
        tokens_used: u64,
    },
    /// First-class honest abstention: zero penalty, immediate clean escalation.
    Abstain { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum JobOutcome {
    Committed,
    /// Small worker escalated, then automatic fallback (Big Model) succeeded and committed.
    CommittedByFallback { worker_reason: String },
    Escalated { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfMetrics {
    pub test_time_ms: u64,
    pub peak_mem_kb: Option<u64>,
    pub estimated_time_complexity: Option<ComplexityClass>,
    pub estimated_space_complexity: Option<ComplexityClass>,
    pub scale_time_ratio: Option<f64>,
    pub scale_mem_ratio: Option<f64>,
}

/// Per-job execution trace for Gantt profiling and framework benchmarking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobTrace {
    pub job_id: String,
    pub task_type: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub lock_wait_ms: u64,
    pub attempts: u8,
    pub tokens_used: u64,
    pub min_decile_logprob: Option<f64>,
    pub perf: Option<PerfMetrics>,
    pub outcome: JobOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmReport {
    pub plan_name: String,
    pub total_wall_ms: u64,
    pub sum_job_ms: u64,
    pub parallelism_speedup: f64,
    pub committed: usize,
    pub committed_by_fallback: usize,
    pub escalated: usize,
    pub total_tokens: u64,
    pub fallback_tokens: u64,
    pub traces: Vec<JobTrace>,
}
