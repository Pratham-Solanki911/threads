use crate::calibrate::ModelProfile;
use crate::contract::{JobOutcome, JobSpec, JobTrace, SwarmPlan, SwarmReport, WorkerOutput};
use crate::gate::{CapabilityLedger, GateDecision, evaluate_candidate, pre_flight_check};
use crate::locks::FileLockManager;
use crate::worker::WorkerBackend;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

/// RAII guard that removes a thread's isolated staging directory on normal exit, early return, or panic.
struct StagingGuard(PathBuf);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The OS-inspired Threads Kernel:
/// - Validates DAG upfront (zero cycles, zero dangling deps)
/// - Dispatches ready jobs concurrently bounded by a Semaphore (GPU/API slot cap)
/// - Isolates each worker in a staging directory
/// - Runs the 3-stage Zero-BS + Complexity Commit Gate
/// - Commits verified diffs under deadlock-free per-file write locks, or rolls back & escalates
pub struct ThreadKernel {
    locks: Arc<FileLockManager>,
    pub ledger: Arc<CapabilityLedger>,
}

impl Default for ThreadKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadKernel {
    pub fn new() -> Self {
        Self {
            locks: Arc::new(FileLockManager::new()),
            ledger: Arc::new(CapabilityLedger::new()),
        }
    }

    #[cfg(test)]
    pub async fn live_lock_count(&self) -> usize {
        self.locks.live_lock_count().await
    }

    /// Validate DAG: no duplicate IDs, no missing deps, no cycles (Kahn's algorithm).
    pub fn validate_dag(jobs: &[JobSpec]) -> Result<(), String> {
        let mut indegree: HashMap<&str, usize> = HashMap::new();
        let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();

        for job in jobs {
            if indegree.insert(job.id.as_str(), 0).is_some() {
                return Err(format!("duplicate job id '{}'", job.id));
            }
            adj.entry(job.id.as_str()).or_default();
        }
        for job in jobs {
            for dep in &job.depends_on {
                if !indegree.contains_key(dep.as_str()) {
                    return Err(format!("job '{}' depends on unknown job '{dep}'", job.id));
                }
                adj.get_mut(dep.as_str()).unwrap().push(job.id.as_str());
                *indegree.get_mut(job.id.as_str()).unwrap() += 1;
            }
        }

        let mut ready: Vec<&str> = indegree
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
            .collect();
        let mut visited = 0usize;
        while let Some(u) = ready.pop() {
            visited += 1;
            for &v in &adj[u] {
                let d = indegree.get_mut(v).unwrap();
                *d -= 1;
                if *d == 0 {
                    ready.push(v);
                }
            }
        }
        if visited != jobs.len() {
            return Err("dependency cycle detected in SwarmPlan DAG".into());
        }
        Ok(())
    }

    pub async fn run_swarm(
        &self,
        plan: &SwarmPlan,
        worker: Arc<dyn WorkerBackend>,
    ) -> Result<SwarmReport, String> {
        self.run_swarm_with_fallback(plan, worker, None, None).await
    }

    /// Execute a swarm with an optional calibrated `ModelProfile` and an optional `fallback`
    /// (Big Model) backend that is automatically recalled ONLY for escalated threads.
    pub async fn run_swarm_with_fallback(
        &self,
        plan: &SwarmPlan,
        worker: Arc<dyn WorkerBackend>,
        fallback: Option<Arc<dyn WorkerBackend>>,
        profile: Option<Arc<ModelProfile>>,
    ) -> Result<SwarmReport, String> {
        Self::validate_dag(&plan.jobs)?;

        let workspace = PathBuf::from(&plan.workspace_dir);
        tokio::fs::create_dir_all(&workspace)
            .await
            .map_err(|e| format!("failed to create workspace dir: {e}"))?;

        let sem = Arc::new(Semaphore::new(plan.max_workers.max(1)));
        let run_start = Instant::now();

        let mut pending: HashMap<String, JobSpec> = plan
            .jobs
            .iter()
            .cloned()
            .map(|j| (j.id.clone(), j))
            .collect();
        let mut committed_ids: HashSet<String> = HashSet::new();
        let mut committed_by_fallback_count = 0usize;
        let mut escalated_ids: HashSet<String> = HashSet::new();
        let mut fallback_tokens = 0u64;
        let mut join_set: JoinSet<(JobTrace, u64)> = JoinSet::new();
        let mut traces: Vec<JobTrace> = Vec::with_capacity(plan.jobs.len());

        loop {
            // 1. Immediately escalate any pending job whose upstream dependency was escalated.
            let blocked_ids: Vec<String> = pending
                .iter()
                .filter(|(_, job)| job.depends_on.iter().any(|d| escalated_ids.contains(d)))
                .map(|(id, _)| id.clone())
                .collect();

            for id in blocked_ids {
                let job = pending.remove(&id).unwrap();
                let now_ms = run_start.elapsed().as_millis() as u64;
                escalated_ids.insert(job.id.clone());
                traces.push(JobTrace {
                    job_id: job.id,
                    task_type: job.task_type,
                    start_ms: now_ms,
                    end_ms: now_ms,
                    lock_wait_ms: 0,
                    attempts: 0,
                    tokens_used: 0,
                    min_decile_logprob: None,
                    perf: None,
                    outcome: JobOutcome::Escalated {
                        reason: "upstream dependency escalated".into(),
                    },
                });
            }

            // 2. Dispatch all jobs whose dependencies are all COMMITTED.
            let ready_ids: Vec<String> = pending
                .iter()
                .filter(|(_, job)| job.depends_on.iter().all(|d| committed_ids.contains(d)))
                .map(|(id, _)| id.clone())
                .collect();

            for id in ready_ids {
                let job = pending.remove(&id).unwrap();
                let sem_c = sem.clone();
                let locks_c = self.locks.clone();
                let ledger_c = self.ledger.clone();
                let worker_c = worker.clone();
                let fb_c = fallback.clone();
                let prof_c = profile.clone();
                let ws_c = workspace.clone();

                join_set.spawn(async move {
                    let _permit = sem_c.acquire_owned().await.unwrap();
                    run_single_job(job, worker_c, fb_c, prof_c, locks_c, ledger_c, &ws_c, run_start)
                        .await
                });
            }

            // 3. Wait for the next completed thread; stop when no active or pending jobs remain.
            match join_set.join_next().await {
                Some(Ok((trace, fb_toks))) => {
                    fallback_tokens += fb_toks;
                    match &trace.outcome {
                        JobOutcome::Committed => {
                            committed_ids.insert(trace.job_id.clone());
                        }
                        JobOutcome::CommittedByFallback { .. } => {
                            committed_ids.insert(trace.job_id.clone());
                            committed_by_fallback_count += 1;
                        }
                        JobOutcome::Escalated { .. } => {
                            escalated_ids.insert(trace.job_id.clone());
                        }
                    }
                    traces.push(trace);
                }
                Some(Err(e)) => return Err(format!("worker task panicked: {e}")),
                None => {
                    if pending.is_empty() {
                        break;
                    }
                }
            }
        }

        // Clean up empty `.threads_stage` parent folder so the workspace stays spotless.
        let stage_root = workspace.join(".threads_stage");
        let _ = tokio::fs::remove_dir(&stage_root).await;

        let total_wall_ms = run_start.elapsed().as_millis() as u64;
        let sum_job_ms: u64 = traces.iter().map(|t| t.end_ms.saturating_sub(t.start_ms)).sum();
        let speedup = if total_wall_ms > 0 {
            sum_job_ms as f64 / total_wall_ms as f64
        } else {
            1.0
        };
        let total_tokens = traces.iter().map(|t| t.tokens_used).sum();

        traces.sort_by_key(|t| (t.start_ms, t.job_id.clone()));

        Ok(SwarmReport {
            plan_name: plan.name.clone(),
            total_wall_ms,
            sum_job_ms,
            parallelism_speedup: speedup,
            committed: committed_ids.len() - committed_by_fallback_count,
            committed_by_fallback: committed_by_fallback_count,
            escalated: escalated_ids.len(),
            total_tokens,
            fallback_tokens,
            traces,
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_single_job(
    job: JobSpec,
    worker: Arc<dyn WorkerBackend>,
    fallback: Option<Arc<dyn WorkerBackend>>,
    profile: Option<Arc<ModelProfile>>,
    locks: Arc<FileLockManager>,
    ledger: Arc<CapabilityLedger>,
    workspace: &Path,
    run_start: Instant,
) -> (JobTrace, u64) {
    let start_ms = run_start.elapsed().as_millis() as u64;
    let model = worker.model_name();

    // Isolated staging directory with unique atomic ID + RAII Drop guard so unverified code
    // NEVER pollutes the real workspace even on panic or task cancellation.
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_dir = workspace
        .join(".threads_stage")
        .join(format!("{}_{}", job.id, seq));
    let _stage_guard = StagingGuard(staging_dir.clone());

    let mut attempts = 0u8;
    let mut total_tokens = 0u64;
    let mut fallback_tokens = 0u64;
    let mut last_logprob = None;
    let mut retry_feedback: Option<String> = None;

    // Stage 1: Pre-Flight Gate (0 iterations)
    let mut worker_result = if let Err(reason) = pre_flight_check(&job, model, &ledger, profile.as_deref()) {
        (JobOutcome::Escalated { reason }, 0u64, None)
    } else {
        loop {
            prepare_staging(&staging_dir, workspace, &job.read_only_files).await;

            let output = match worker.execute(&job, retry_feedback.as_deref()).await {
                Ok(o) => o,
                Err(e) => {
                    ledger.record(model, &job.task_type, false);
                    break (
                        JobOutcome::Escalated {
                            reason: format!("worker_error: {e}"),
                        },
                        0,
                        None,
                    );
                }
            };

            let attempt_idx = attempts;
            attempts += 1;

            match output {
                WorkerOutput::Abstain { reason } => {
                    ledger.record(model, &job.task_type, false);
                    break (
                        JobOutcome::Escalated {
                            reason: format!("worker_abstained: {reason}"),
                        },
                        0,
                        None,
                    );
                }
                WorkerOutput::Candidate {
                    files,
                    min_decile_logprob,
                    tokens_used,
                } => {
                    total_tokens += tokens_used;
                    last_logprob = min_decile_logprob;

                    match evaluate_candidate(
                        &job,
                        &staging_dir,
                        &files,
                        min_decile_logprob,
                        attempt_idx,
                        profile.as_deref(),
                    )
                    .await
                    {
                        GateDecision::Commit(metrics) => {
                            match locks.commit_files(workspace, &files).await {
                                Ok(wait_ms) => {
                                    ledger.record(model, &job.task_type, true);
                                    break (JobOutcome::Committed, wait_ms, metrics);
                                }
                                Err(e) => {
                                    break (
                                        JobOutcome::Escalated {
                                            reason: format!("commit_io_error: {e}"),
                                        },
                                        0,
                                        metrics,
                                    );
                                }
                            }
                        }
                        GateDecision::RetryOnce { feedback } => {
                            let prev_code = files
                                .iter()
                                .map(|(k, v)| format!("--- {k} ---\n{v}"))
                                .collect::<Vec<_>>()
                                .join("\n");
                            retry_feedback = Some(format!(
                                "Your previous code:\n{prev_code}\n\nTest failure output:\n{feedback}"
                            ));
                            continue;
                        }
                        GateDecision::Escalate { reason } => {
                            ledger.record(model, &job.task_type, false);
                            break (JobOutcome::Escalated { reason }, 0, None);
                        }
                    }
                }
            }
        }
    };

    // Automatic Fallback Recall: if small worker escalated and a Big Model fallback is configured,
    // invoke the fallback on ONLY this thread through the exact same Kernel Commit Gate.
    if let (JobOutcome::Escalated { reason }, Some(fb_backend)) = (&worker_result.0, fallback) {
        let worker_reason = reason.clone();
        prepare_staging(&staging_dir, workspace, &job.read_only_files).await;
        let fb_hint = format!(
            "Small worker ({model}) escalated with: {worker_reason}. Implement the complete contract cleanly."
        );
        if let Ok(WorkerOutput::Candidate {
            files,
            min_decile_logprob,
            tokens_used,
        }) = fb_backend.execute(&job, Some(&fb_hint)).await
        {
            attempts += 1;
            fallback_tokens += tokens_used;
            total_tokens += tokens_used;
            last_logprob = min_decile_logprob;
            if let GateDecision::Commit(metrics) =
                evaluate_candidate(&job, &staging_dir, &files, min_decile_logprob, 0, None).await
                && let Ok(wait_ms) = locks.commit_files(workspace, &files).await
            {
                worker_result = (
                    JobOutcome::CommittedByFallback { worker_reason },
                    wait_ms,
                    metrics,
                );
            }
        }
    }

    let (outcome, lock_wait_ms, perf) = worker_result;

    // `_stage_guard` cleans up `staging_dir` automatically on drop.
    (
        JobTrace {
            job_id: job.id,
            task_type: job.task_type,
            start_ms,
            end_ms: run_start.elapsed().as_millis() as u64,
            lock_wait_ms,
            attempts,
            tokens_used: total_tokens,
            min_decile_logprob: last_logprob,
            perf,
            outcome,
        },
        fallback_tokens,
    )
}

async fn prepare_staging(staging_dir: &Path, workspace: &Path, read_only_files: &[String]) {
    let _ = tokio::fs::remove_dir_all(staging_dir).await;
    let _ = tokio::fs::create_dir_all(staging_dir).await;
    for ro in read_only_files {
        let src = workspace.join(ro);
        let dst = staging_dir.join(ro);
        if src.exists() {
            if let Some(p) = dst.parent() {
                let _ = tokio::fs::create_dir_all(p).await;
            }
            let _ = tokio::fs::copy(&src, &dst).await;
        }
    }
}
