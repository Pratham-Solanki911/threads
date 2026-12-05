use crate::calibrate::ModelProfile;
use crate::contract::{ComplexityClass, JobSpec, PerfBudget, PerfMetrics};
use crate::locks::FileLockManager;
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::process::Command;

/// Hard upper bound on distinct `(model, task_type)` entries in the capability ledger
/// to guarantee bounded memory in long-running MCP sessions.
const MAX_LEDGER_ENTRIES: usize = 1024;
/// Default ceiling for any test command when no `perf_budget.max_time_ms` is specified.
const DEFAULT_CMD_TIMEOUT_MS: u64 = 15_000;

/// Tracks rolling first-pass win rates per `(model, task_type)` so hopeless categories
/// skip the small worker in 0 iterations.
#[derive(Default)]
pub struct CapabilityLedger {
    stats: Mutex<HashMap<(String, String), (u32, u32)>>, // (passes, total)
}

impl CapabilityLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, model: &str, task_type: &str, passed: bool) {
        let mut map = self.stats.lock().unwrap();
        let key = (model.to_string(), task_type.to_string());
        if !map.contains_key(&key) && map.len() >= MAX_LEDGER_ENTRIES {
            // Evict lowest-sample entry to stay strictly memory-bounded.
            if let Some(victim) = map
                .iter()
                .min_by_key(|(_, (_, total))| *total)
                .map(|(k, _)| k.clone())
            {
                map.remove(&victim);
            }
        }
        let entry = map.entry(key).or_insert((0, 0));
        if passed {
            entry.0 += 1;
        }
        entry.1 += 1;
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.stats.lock().unwrap().len()
    }

    /// Returns Some(win_rate) once at least `min_samples` observations exist.
    pub fn win_rate(&self, model: &str, task_type: &str, min_samples: u32) -> Option<f64> {
        let map = self.stats.lock().unwrap();
        map.get(&(model.to_string(), task_type.to_string()))
            .and_then(|&(passes, total)| {
                if total >= min_samples {
                    Some(passes as f64 / total as f64)
                } else {
                    None
                }
            })
    }
}

#[derive(Debug, Clone)]
pub enum GateDecision {
    Commit(Option<PerfMetrics>),
    /// Only allowed for minor local glitches (syntax slip, localized edge case).
    RetryOnce { feedback: String },
    /// Immediate escalation (0 wasted retries): BS bluff, hallucinated API, complexity blowup, or thrashing.
    Escalate { reason: String },
}

/// Stage 1 (Pre-Flight): Decide in <1ms before spawning a small worker whether it is even capable.
pub fn pre_flight_check(
    job: &JobSpec,
    model_name: &str,
    ledger: &CapabilityLedger,
    profile: Option<&ModelProfile>,
) -> Result<(), String> {
    if job.high_risk {
        return Err("pre_flight: job marked high_risk by Architect".into());
    }
    if let (Some(prof), Some(tier)) = (profile, job.difficulty_tier)
        && prof.skip_tiers.contains(&tier)
    {
        return Err(format!(
            "pre_flight: calibrated profile skips tier {tier} for {}",
            prof.model
        ));
    }
    if job.owned_files.len() > 3 {
        return Err(format!(
            "pre_flight: scope too wide for 7B worker ({} owned files > 3)",
            job.owned_files.len()
        ));
    }
    // Rough char->token proxy (~4 chars/token); 7B reasoning degrades sharply past ~6K prompt tokens.
    if job.prompt.len() > 24_000 {
        return Err("pre_flight: contract prompt exceeds 7B context sweet-spot (~6K tokens)".into());
    }
    if let Some(rate) = ledger.win_rate(model_name, &job.task_type, 3)
        && rate < 0.45
    {
        return Err(format!(
            "pre_flight: ledger win_rate for ({model_name}, {}) is {:.0}% (< 45%)",
            job.task_type,
            rate * 100.0
        ));
    }
    Ok(())
}

/// Stage 2 (Anti-BS Static Gate): Runs in <5ms before any test execution.
/// Catches small-model bluffing: stubs, placeholders, lint/type suppressions, and empty outputs.
pub fn static_anti_bs_scan(files: &HashMap<String, String>) -> Result<(), String> {
    if files.is_empty() {
        return Err("anti_bs: worker produced zero files".into());
    }

    const BANNED_MARKERS: &[(&str, &str)] = &[
        ("todo!(", "Rust todo!() stub"),
        ("unimplemented!(", "Rust unimplemented!() stub"),
        ("NotImplementedError", "Python NotImplementedError stub"),
        ("throw new Error(\"not implemented", "JS/TS not-implemented stub"),
        ("# type: ignore", "Python type-check bypass"),
        ("@ts-ignore", "TypeScript type-check bypass"),
        ("@ts-nocheck", "TypeScript file-level check bypass"),
        ("eslint-disable", "ESLint bypass"),
        ("// TODO", "TODO placeholder"),
        ("# TODO", "TODO placeholder"),
        ("// FIXME", "FIXME placeholder"),
        ("# FIXME", "FIXME placeholder"),
    ];

    for (path, content) in files {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return Err(format!("anti_bs: empty file '{path}'"));
        }
        for &(marker, label) in BANNED_MARKERS {
            if content.contains(marker) {
                return Err(format!("anti_bs: detected {label} in '{path}'"));
            }
        }
        // Catch Python bare `pass` function bodies.
        let lines: Vec<&str> = content.lines().collect();
        for win in lines.windows(2) {
            if win[0].trim_start().starts_with("def ") && win[1].trim() == "pass" {
                return Err(format!(
                    "anti_bs: detected bare `pass` function stub in '{path}'"
                ));
            }
        }
    }
    Ok(())
}

/// Infer empirical Big-O class from a 2-point scaling probe (N1 -> N2) using the power-law slope:
///   alpha = ln(v2 / v1) / ln(N2 / N1)
/// Works identically for time (ms) and space (KB delta).
/// mytail: noisy if v1 is near 0 or process startup dominates; emit `THREADS_TIME_MS=` in-process for crisp ratios.
pub fn estimate_complexity(n_small: u64, n_large: u64, v_small: f64, v_large: f64) -> (ComplexityClass, f64) {
    let r = (n_large.max(2) as f64) / (n_small.max(1) as f64);
    let v1 = v_small.max(0.01);
    let v2 = v_large.max(0.01);
    let ratio = v2 / v1;
    let alpha = if r > 1.0 && ratio > 0.0 {
        ratio.ln() / r.ln()
    } else {
        0.0
    };

    let class = if alpha < 0.25 {
        ComplexityClass::O1
    } else if alpha <= 1.15 {
        ComplexityClass::ON
    } else if alpha <= 1.55 {
        ComplexityClass::ONLogN
    } else {
        ComplexityClass::ON2OrWorse
    };
    (class, ratio)
}

struct CmdRun {
    success: bool,
    elapsed_ms: u64,
    /// Optional in-process measured compute time (`THREADS_TIME_MS=<f64>`) to eliminate shell startup jitter.
    measured_time_ms: Option<f64>,
    peak_mem_kb: Option<u64>,
    stderr_and_stdout: String,
}

async fn run_shell_measured(
    cmd: &str,
    cwd: &Path,
    env_extra: Option<(&str, String)>,
    timeout_ms: u64,
) -> CmdRun {
    let start = Instant::now();

    let mut command = if cfg!(windows) {
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-Command", cmd]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", cmd]);
        c
    };

    command
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Guarantee no orphaned child processes if the future is dropped or times out.
        .kill_on_drop(true);

    if let Some((k, v)) = env_extra {
        command.env(k, v);
    }

    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => {
            return CmdRun {
                success: false,
                elapsed_ms: start.elapsed().as_millis() as u64,
                measured_time_ms: None,
                peak_mem_kb: None,
                stderr_and_stdout: format!("spawn error: {e}"),
            };
        }
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let read_out = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let _ = tokio::io::AsyncReadExt::read_to_end(&mut s, &mut buf).await;
        }
        buf
    });
    let read_err = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let _ = tokio::io::AsyncReadExt::read_to_end(&mut s, &mut buf).await;
        }
        buf
    });

    let dur = Duration::from_millis(timeout_ms.max(100));
    match tokio::time::timeout(dur, child.wait()).await {
        Ok(Ok(status)) => {
            let elapsed_ms = start.elapsed().as_millis() as u64;
            let out_bytes = read_out.await.unwrap_or_default();
            let err_bytes = read_err.await.unwrap_or_default();
            let stdout = String::from_utf8_lossy(&out_bytes);
            let stderr = String::from_utf8_lossy(&err_bytes);
            let combined = format!("{stdout}\n{stderr}");

            // mytail: portable hooks parse optional `THREADS_TIME_MS=` / `THREADS_MEM_KB=` emitted by test harness;
            // upgrade to OS-native JobObject/GetProcessMemoryInfo (Windows) or wait4 rusage (Unix) if needed.
            let measured_time_ms = combined.lines().find_map(|line| {
                line.trim()
                    .strip_prefix("THREADS_TIME_MS=")
                    .and_then(|v| v.trim().parse::<f64>().ok())
            });
            let peak_mem_kb = combined.lines().find_map(|line| {
                line.trim()
                    .strip_prefix("THREADS_MEM_KB=")
                    .and_then(|v| v.trim().parse::<u64>().ok())
            });

            CmdRun {
                success: status.success(),
                elapsed_ms,
                measured_time_ms,
                peak_mem_kb,
                stderr_and_stdout: combined,
            }
        }
        Ok(Err(e)) => {
            read_out.abort();
            read_err.abort();
            CmdRun {
                success: false,
                elapsed_ms: start.elapsed().as_millis() as u64,
                measured_time_ms: None,
                peak_mem_kb: None,
                stderr_and_stdout: format!("wait error: {e}"),
            }
        }
        Err(_) => {
            // Explicitly kill AND reap the child so Windows releases its CWD handle on staging_dir
            // before StagingGuard::drop removes the directory (zero directory or handle leaks).
            let _ = child.kill().await;
            let _ = child.wait().await;
            read_out.abort();
            read_err.abort();
            CmdRun {
                success: false,
                elapsed_ms: start.elapsed().as_millis() as u64,
                measured_time_ms: None,
                peak_mem_kb: None,
                stderr_and_stdout: format!(
                    "timeout_killed: command exceeded {timeout_ms}ms (possible infinite loop)"
                ),
            }
        }
    }
}

/// Stage 3 (Full Kernel Commit Gate):
/// 1. Lease & RO protection check
/// 2. Static Anti-BS scan
/// 3. Stage files into isolated directory
/// 4. Visible minor tests + Held-out tests
/// 5. Time, Space, and Empirical Big-O complexity check
/// 6. Uncertainty + Error-class triage (0-retry escalate vs 1-retry glitch)
pub async fn evaluate_candidate(
    job: &JobSpec,
    staging_dir: &Path,
    files: &HashMap<String, String>,
    min_decile_logprob: Option<f64>,
    attempt: u8,
    profile: Option<&ModelProfile>,
) -> GateDecision {
    // 1. Strict RW lease & RO file protection -> instant escalate (0 retries).
    if let Err(e) = FileLockManager::validate_lease(files, &job.owned_files, &job.read_only_files) {
        return GateDecision::Escalate { reason: e };
    }

    // 2. Deterministic Anti-BS scan -> instant escalate (0 retries).
    if let Err(e) = static_anti_bs_scan(files) {
        return GateDecision::Escalate { reason: e };
    }

    // 3. Materialize candidate into isolated staging dir (never touches real workspace).
    for (rel, content) in files {
        let full = staging_dir.join(rel);
        if let Some(parent) = full.parent()
            && let Err(e) = tokio::fs::create_dir_all(parent).await
        {
            return GateDecision::Escalate {
                reason: format!("staging mkdir failed: {e}"),
            };
        }
        if let Err(e) = tokio::fs::write(&full, content).await {
            return GateDecision::Escalate {
                reason: format!("staging write failed: {e}"),
            };
        }
    }

    let mut total_test_ms = 0u64;
    let mut peak_mem_kb = None;
    let cmd_timeout_ms = job
        .perf_budget
        .as_ref()
        .map(|b| b.max_time_ms.saturating_mul(2).max(1_000))
        .unwrap_or(DEFAULT_CMD_TIMEOUT_MS);

    // 4a. Run visible minor testcases.
    if let Some(cmd) = &job.visible_test_cmd {
        let res = run_shell_measured(cmd, staging_dir, None, cmd_timeout_ms).await;
        total_test_ms += res.elapsed_ms;
        peak_mem_kb = peak_mem_kb.max(res.peak_mem_kb);
        if !res.success {
            return triage_test_failure(
                "visible_test",
                &res.stderr_and_stdout,
                min_decile_logprob,
                attempt,
                job.max_retries,
                profile,
            );
        }
    }

    // 4b. Run held-out (hidden) testcases — failing hidden tests after passing visible tests
    // often signals overfitting/hardcoding; escalate immediately if out of retries or high uncertainty.
    if let Some(cmd) = &job.held_out_test_cmd {
        let res = run_shell_measured(cmd, staging_dir, None, cmd_timeout_ms).await;
        total_test_ms += res.elapsed_ms;
        peak_mem_kb = peak_mem_kb.max(res.peak_mem_kb);
        if !res.success {
            return GateDecision::Escalate {
                reason: format!(
                    "held_out_test_failed (possible spec gap or overfitting): {}",
                    truncate(&res.stderr_and_stdout, 220)
                ),
            };
        }
    }

    // 5. Time, Space & Empirical Complexity Gate.
    let mut metrics = PerfMetrics {
        test_time_ms: total_test_ms,
        peak_mem_kb,
        estimated_time_complexity: None,
        estimated_space_complexity: None,
        scale_time_ratio: None,
        scale_mem_ratio: None,
    };
    if let Some(budget) = &job.perf_budget
        && let Err(reason) = check_perf_budget(budget, staging_dir, &mut metrics).await
    {
        // Complexity violation (too slow/bloated OR fake O(1) cheat) -> immediate escalate, 0 retries.
        return GateDecision::Escalate { reason };
    }

    GateDecision::Commit(Some(metrics))
}

async fn check_perf_budget(
    budget: &PerfBudget,
    staging_dir: &Path,
    metrics: &mut PerfMetrics,
) -> Result<(), String> {
    if metrics.test_time_ms > budget.max_time_ms {
        return Err(format!(
            "perf_budget: test_time {}ms exceeded ceiling {}ms",
            metrics.test_time_ms, budget.max_time_ms
        ));
    }
    if let (Some(max_kb), Some(actual_kb)) = (budget.max_mem_kb, metrics.peak_mem_kb)
        && actual_kb > max_kb
    {
        return Err(format!(
            "perf_budget: peak_mem {}KB exceeded ceiling {}KB",
            actual_kb, max_kb
        ));
    }

    if let Some(scale_cmd) = &budget.scaling_cmd {
        let probe_timeout = budget.max_time_ms.saturating_mul(2).max(1_000);
        let small = run_shell_measured(
            scale_cmd,
            staging_dir,
            Some(("THREADS_SCALE_N", budget.n_small.to_string())),
            probe_timeout,
        )
        .await;
        if !small.success {
            return Err(format!(
                "perf_budget: scaling probe failed at N={}: {}",
                budget.n_small,
                truncate(&small.stderr_and_stdout, 180)
            ));
        }

        let large = run_shell_measured(
            scale_cmd,
            staging_dir,
            Some(("THREADS_SCALE_N", budget.n_large.to_string())),
            probe_timeout,
        )
        .await;
        if !large.success {
            return Err(format!(
                "perf_budget: scaling probe failed at N={}: {}",
                budget.n_large,
                truncate(&large.stderr_and_stdout, 180)
            ));
        }

        metrics.peak_mem_kb = metrics
            .peak_mem_kb
            .max(small.peak_mem_kb)
            .max(large.peak_mem_kb);
        if let (Some(max_kb), Some(actual_kb)) = (budget.max_mem_kb, metrics.peak_mem_kb)
            && actual_kb > max_kb
        {
            return Err(format!(
                "perf_budget: scaling peak_mem {}KB exceeded ceiling {}KB",
                actual_kb, max_kb
            ));
        }

        // Time complexity check (prefers in-process THREADS_TIME_MS to avoid shell startup noise).
        let t_small = small.measured_time_ms.unwrap_or(small.elapsed_ms as f64);
        let t_large = large.measured_time_ms.unwrap_or(large.elapsed_ms as f64);
        let (t_class, t_ratio) = estimate_complexity(budget.n_small, budget.n_large, t_small, t_large);
        metrics.estimated_time_complexity = Some(t_class);
        metrics.scale_time_ratio = Some(t_ratio);

        if t_class > budget.max_time_complexity {
            return Err(format!(
                "time_complexity_violation: inferred {t_class} (ratio {t_ratio:.1}x for N={}->{}) exceeds max {}",
                budget.n_small, budget.n_large, budget.max_time_complexity
            ));
        }
        if let Some(min_t) = budget.min_time_complexity
            && t_class < min_t
        {
            return Err(format!(
                "time_complexity_underflow: inferred {t_class} (ratio {t_ratio:.1}x) below min {min_t} (possible hardcoded/stub cheat)"
            ));
        }

        // Space complexity check (when harness emits THREADS_MEM_KB at both N_small and N_large).
        if let (Some(m_small), Some(m_large)) = (small.peak_mem_kb, large.peak_mem_kb) {
            let (s_class, s_ratio) =
                estimate_complexity(budget.n_small, budget.n_large, m_small as f64, m_large as f64);
            metrics.estimated_space_complexity = Some(s_class);
            metrics.scale_mem_ratio = Some(s_ratio);

            if let Some(max_s) = budget.max_space_complexity
                && s_class > max_s
            {
                return Err(format!(
                    "space_complexity_violation: inferred {s_class} (ratio {s_ratio:.1}x) exceeds max {max_s}"
                ));
            }
            if let Some(min_s) = budget.min_space_complexity
                && s_class < min_s
            {
                return Err(format!(
                    "space_complexity_underflow: inferred {s_class} (ratio {s_ratio:.1}x) below min {min_s}"
                ));
            }
        }
    }

    Ok(())
}

/// Parse Python `unittest` dot-summary line (e.g. `..F..E..`) into `(passed, total)`.
pub fn parse_unittest_pass_ratio(output: &str) -> Option<(usize, usize)> {
    for line in output.lines() {
        let t = line.trim();
        if t.len() >= 2 && t.chars().all(|c| matches!(c, '.' | 'F' | 'E' | 's')) {
            let passed = t.chars().filter(|&c| c == '.').count();
            return Some((passed, t.len()));
        }
    }
    None
}

/// Detect single-point crashes (typo, syntax, missing local name, wrong arg count) where
/// 100% of tests can fail from a single 1-line glitch and 1 retry has high ROI.
fn is_single_point_crash(output: &str) -> bool {
    output.contains("SyntaxError")
        || output.contains("IndentationError")
        || output.contains("NameError")
        || output.contains("TypeError:")
}

/// Error-class triage: separates 0-retry incapability from 1-retry local glitches
/// using error kind + calibrated per-model assertion retry threshold.
fn triage_test_failure(
    stage: &str,
    output: &str,
    min_decile_logprob: Option<f64>,
    attempt: u8,
    max_retries: u8,
    profile: Option<&ModelProfile>,
) -> GateDecision {
    // High token uncertainty on Attempt 1 -> worker was guessing -> 0 retries.
    if let Some(lp) = min_decile_logprob
        && lp < -2.2
    {
        return GateDecision::Escalate {
            reason: format!(
                "{stage}_failed + high uncertainty (min_decile_logprob={lp:.2} < -2.2)"
            ),
        };
    }

    // Timeout / infinite loop -> instant escalate, 0 retries.
    if output.contains("timeout_killed:") {
        return GateDecision::Escalate {
            reason: format!("{stage}_failed: {}", truncate(output, 160)),
        };
    }

    // Hallucinated API / missing module -> retrying rarely invents real API knowledge.
    let lower = output.to_lowercase();
    if lower.contains("modulenotfounderror")
        || lower.contains("cannot find module")
        || lower.contains("unresolved import")
        || lower.contains("has no attribute")
    {
        return GateDecision::Escalate {
            reason: format!(
                "{stage}_failed: hallucinated API/import ({})",
                truncate(output, 160)
            ),
        };
    }

    // Calibrated semantic-assertion floor: only applies when NOT a single-point crash
    // and when a calibrated ModelProfile says retries below this ratio don't pay off.
    if let Some(prof) = profile
        && prof.min_retry_assertion_ratio > 0.0
        && !is_single_point_crash(output)
        && let Some((passed, total)) = parse_unittest_pass_ratio(output)
    {
        let ratio = passed as f64 / total.max(1) as f64;
        if ratio < prof.min_retry_assertion_ratio {
            return GateDecision::Escalate {
                reason: format!(
                    "{stage}_failed: assertion pass {passed}/{total} ({:.0}%) below calibrated floor {:.0}% for {}",
                    ratio * 100.0,
                    prof.min_retry_assertion_ratio * 100.0,
                    prof.model
                ),
            };
        }
    }

    if attempt >= max_retries {
        return GateDecision::Escalate {
            reason: format!(
                "{stage}_failed after {} attempt(s): {}",
                attempt + 1,
                truncate(output, 180)
            ),
        };
    }

    GateDecision::RetryOnce {
        feedback: tail_truncate(output, 1200),
    }
}

fn tail_truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let start = s.len() - max;
        // Align to UTF-8 char boundary.
        let mut idx = start;
        while idx < s.len() && !s.is_char_boundary(idx) {
            idx += 1;
        }
        format!("...{}", &s[idx..])
    }
}

fn truncate(s: &str, max: usize) -> String {
    let clean = s.replace(['\r', '\n'], " ");
    if clean.len() <= max {
        clean
    } else {
        format!("{}...", &clean[..max])
    }
}
