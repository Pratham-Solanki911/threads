use crate::contract::{JobOutcome, JobSpec, SwarmPlan};
use crate::scheduler::ThreadKernel;
use crate::worker::WorkerBackend;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

/// Empirical per-model capability profile produced by `threads calibrate`.
/// Replaces hardcoded retry/routing guesses with measured recovery behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub model: String,
    pub tier1_pass_rate: f64,
    pub tier2_pass_rate: f64,
    pub tier3_pass_rate: f64,
    /// Difficulty tiers (1..=3) where this model should be skipped in 0 shots.
    pub skip_tiers: Vec<u8>,
    /// Minimum AssertionError pass ratio required on Attempt #1 to justify Attempt #2.
    /// Single-point crashes (SyntaxError/NameError/TypeError) always remain retryable.
    pub min_retry_assertion_ratio: f64,
}

impl ModelProfile {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("profile read failed: {e}"))?;
        serde_json::from_str(&raw).map_err(|e| format!("profile parse failed: {e}"))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let raw =
            serde_json::to_string_pretty(self).map_err(|e| format!("profile json error: {e}"))?;
        std::fs::write(path, raw).map_err(|e| format!("profile write failed: {e}"))
    }
}

/// Built-in 6-task stratified Python calibration ladder (2 Easy, 2 Medium, 2 Hard).
/// Runs in parallel in ~25-45s on a single GPU to measure a model's real capability floor.
pub fn calibration_plan(workspace_dir: &str) -> SwarmPlan {
    SwarmPlan {
        name: "threads_calibration_ladder".into(),
        max_workers: 4,
        workspace_dir: workspace_dir.to_string(),
        output_format: Default::default(),
        jobs: vec![
            // --- Tier 1: Bounded helpers ---
            JobSpec {
                id: "t1_rle".into(),
                depends_on: vec![],
                task_type: "tier1_helper".into(),
                difficulty_tier: Some(1),
                high_risk: false,
                owned_files: vec!["rle.py".into()],
                read_only_files: vec![],
                prompt: "Implement `encode(s: str) -> str` and `decode(s: str) -> str` for run-length encoding in `rle.py` (e.g. 'AABBB'->'2A3B', single chars have no count: 'A'->'A', empty->'').".into(),
                visible_test_cmd: Some(
                    "python3 -c \"import rle; assert rle.encode('')==''; assert rle.encode('AABBB')=='2A3B'; assert rle.encode('ABCD')=='ABCD'; assert rle.decode('2A3B')=='AABBB'; assert rle.decode('12WB12W3B')=='WWWWWWWWWWWWBWWWWWWWWWWWWBBB'\"".into(),
                ),
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            JobSpec {
                id: "t1_flatten".into(),
                depends_on: vec![],
                task_type: "tier1_helper".into(),
                difficulty_tier: Some(1),
                high_risk: false,
                owned_files: vec!["flatten.py".into()],
                read_only_files: vec![],
                prompt: "Implement `flatten(iterable) -> list` in `flatten.py` that arbitrarily flattens nested lists/tuples while omitting `None` values (preserve `0` and `False`).".into(),
                visible_test_cmd: Some(
                    "python3 -c \"import flatten; assert flatten.flatten([1,[2,None,[3,0]],False])==[1,2,3,0,False]; assert flatten.flatten([None,[None]])==[]\"".into(),
                ),
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            // --- Tier 2: Stateful classes & edge cases ---
            JobSpec {
                id: "t2_lru".into(),
                depends_on: vec![],
                task_type: "tier2_stateful".into(),
                difficulty_tier: Some(2),
                high_risk: false,
                owned_files: vec!["lru.py".into()],
                read_only_files: vec![],
                prompt: "Implement `class LRUCache` in `lru.py` with `__init__(self, capacity: int)`, `get(self, key) -> int` (returns -1 if missing, marks MRU), and `put(self, key, value)` (evicts LRU when over capacity, updates existing key in-place and marks MRU). Handle capacity <= 0 safely.".into(),
                visible_test_cmd: Some(
                    "python3 -c \"from lru import LRUCache; c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(1,10); c.put(4,4); assert c.get(3)==-1 and c.get(1)==10; z=LRUCache(0); z.put(1,1); assert z.get(1)==-1\"".into(),
                ),
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            JobSpec {
                id: "t2_intervals".into(),
                depends_on: vec![],
                task_type: "tier2_stateful".into(),
                difficulty_tier: Some(2),
                high_risk: false,
                owned_files: vec!["intervals.py".into()],
                read_only_files: vec![],
                prompt: "Implement `merge_and_subtract(includes: list[tuple[int,int]], excludes: list[tuple[int,int]]) -> list[tuple[int,int]]` in `intervals.py` for half-open intervals `[start, end)`. Merge overlapping/adjacent includes, then subtract all excludes, returning sorted non-empty disjoint intervals.".into(),
                visible_test_cmd: Some(
                    "python3 -c \"from intervals import merge_and_subtract; assert merge_and_subtract([(0,10),(8,15)],[(3,5),(12,20)])==[(0,3),(5,12)]; assert merge_and_subtract([(1,5)],[(0,10)])==[]; assert merge_and_subtract([(1,3),(3,5)],[])==[(1,5)]\"".into(),
                ),
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            // --- Tier 3: Algorithmic / Parser ---
            JobSpec {
                id: "t3_expr".into(),
                depends_on: vec![],
                task_type: "tier3_parser".into(),
                difficulty_tier: Some(3),
                high_risk: false,
                owned_files: vec!["expr.py".into()],
                read_only_files: vec![],
                prompt: "Implement `eval_expr(s: str) -> int` in `expr.py` WITHOUT using Python `eval`/`exec`/`ast.literal_eval`. Support integers, unary `-`, binary `+`, `-`, `*`, `/` (truncating toward zero), parentheses `(...)`, and whitespace. Raise `ValueError` on mismatched parens or invalid syntax.".into(),
                visible_test_cmd: Some(
                    "python3 -c \"import expr, inspect; src=inspect.getsource(expr); assert 'eval(' not in src; assert expr.eval_expr('3 + 4 * (2 - 5) / 2')==-3; assert expr.eval_expr('-(-5 + 2) * 3')==9; \
                    ok=False\ntry:\n expr.eval_expr('(1+2')\nexcept ValueError:\n ok=True\nassert ok\"".into(),
                ),
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            JobSpec {
                id: "t3_topo".into(),
                depends_on: vec![],
                task_type: "tier3_algo".into(),
                difficulty_tier: Some(3),
                high_risk: false,
                owned_files: vec!["topo.py".into()],
                read_only_files: vec![],
                prompt: "Implement `lex_topo_sort(nodes: list[str], edges: list[tuple[str,str]]) -> list[str]` in `topo.py` returning the lexicographically smallest topological ordering of `nodes` given directed edges `(u, v)` meaning `u` before `v`. Raise `ValueError` on cycle.".into(),
                visible_test_cmd: Some(
                    "python3 -c \"from topo import lex_topo_sort; assert lex_topo_sort(['c','a','b','d'],[('c','a'),('b','a')])==['b','c','a','d']; \
                    ok=False\ntry:\n lex_topo_sort(['a','b'],[('a','b'),('b','a')])\nexcept ValueError:\n ok=True\nassert ok\"".into(),
                ),
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
        ],
    }
}

/// Run the calibration ladder and derive a data-driven `ModelProfile`.
pub async fn calibrate_model(
    worker: Arc<dyn WorkerBackend>,
    workspace_dir: &str,
) -> Result<ModelProfile, String> {
    let kernel = ThreadKernel::new();
    let plan = calibration_plan(workspace_dir);
    let report = kernel.run_swarm(&plan, worker.clone()).await?;

    let rate = |prefix: &str| -> f64 {
        let mut pass = 0usize;
        let mut tot = 0usize;
        for t in &report.traces {
            if t.job_id.starts_with(prefix) {
                tot += 1;
                if matches!(t.outcome, JobOutcome::Committed) {
                    pass += 1;
                }
            }
        }
        if tot == 0 { 0.0 } else { pass as f64 / tot as f64 }
    };

    let t1 = rate("t1_");
    let t2 = rate("t2_");
    let t3 = rate("t3_");

    let mut skip_tiers = Vec::new();
    if t1 < 0.34 {
        skip_tiers.push(1);
    }
    if t2 < 0.34 {
        skip_tiers.push(2);
    }
    if t3 < 0.34 {
        skip_tiers.push(3);
    }

    // Measure whether Attempt #2 actually recovered failed Attempt #1s during calibration.
    let mut retried = 0usize;
    let mut recovered = 0usize;
    for t in &report.traces {
        if t.attempts >= 2 {
            retried += 1;
            if matches!(t.outcome, JobOutcome::Committed) {
                recovered += 1;
            }
        }
    }
    // If retries never recovered on calibration, raise assertion retry floor to 0.50;
    // if retries DO recover, keep floor permissive (0.20) so capable models can fix bugs.
    let min_retry_assertion_ratio = if retried >= 2 && recovered == 0 {
        0.50
    } else {
        0.20
    };

    Ok(ModelProfile {
        model: worker.model_name().to_string(),
        tier1_pass_rate: t1,
        tier2_pass_rate: t2,
        tier3_pass_rate: t3,
        skip_tiers,
        min_retry_assertion_ratio,
    })
}
