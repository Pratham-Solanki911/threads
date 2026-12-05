mod calibrate;
mod contract;
mod gate;
mod locks;
mod mcp;
mod scheduler;
mod worker;

use calibrate::{ModelProfile, calibrate_model};
use contract::{ComplexityClass, JobOutcome, JobSpec, PerfBudget, SwarmPlan, SwarmReport, WorkerOutput};
use scheduler::ThreadKernel;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use worker::{OpenAiCompatWorker, ScriptedWorker};

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bench") | None => run_demo_bench().await,
        Some("run") => {
            let json_out = args.iter().any(|a| a == "--json");
            let mut profile_path: Option<PathBuf> = None;
            let mut fallback_model: Option<String> = None;
            let mut pos: Vec<String> = Vec::new();
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => i += 1,
                    "--profile" => {
                        profile_path = args.get(i + 1).map(PathBuf::from);
                        i += 2;
                    }
                    "--fallback-model" => {
                        fallback_model = args.get(i + 1).cloned();
                        i += 2;
                    }
                    other => {
                        pos.push(other.to_string());
                        i += 1;
                    }
                }
            }

            let plan_path = pos
                .first()
                .expect("usage: threads run <plan.json> [endpoint] [model] [--profile <p>] [--fallback-model <m>] [--json]");
            let endpoint = pos
                .get(1)
                .cloned()
                .unwrap_or_else(|| "http://localhost:11434/v1/chat/completions".into());
            let model = pos
                .get(2)
                .cloned()
                .unwrap_or_else(|| "qwen2.5-coder:7b".into());
            let api_key = std::env::var("THREADS_API_KEY").ok();

            let raw = std::fs::read_to_string(plan_path).expect("failed to read plan JSON");
            let plan: SwarmPlan = serde_json::from_str(&raw).expect("invalid SwarmPlan JSON");
            let profile = profile_path
                .map(|p| Arc::new(ModelProfile::load(&p).expect("failed to load ModelProfile")));
            let fallback: Option<Arc<dyn worker::WorkerBackend>> = fallback_model.map(|fm| {
                let fb_ep = std::env::var("THREADS_FALLBACK_ENDPOINT")
                    .unwrap_or_else(|_| endpoint.clone());
                let fb_key = std::env::var("THREADS_FALLBACK_API_KEY").ok().or(api_key.clone());
                Arc::new(OpenAiCompatWorker::new(fb_ep, fm, fb_key)) as Arc<dyn worker::WorkerBackend>
            });

            let kernel = ThreadKernel::new();
            let backend = Arc::new(OpenAiCompatWorker::new(endpoint, model, api_key));
            match kernel
                .run_swarm_with_fallback(&plan, backend, fallback, profile)
                .await
            {
                Ok(report) => {
                    if json_out {
                        println!("{}", serde_json::to_string(&report).unwrap());
                    } else {
                        print_report(&report);
                    }
                }
                Err(e) => {
                    eprintln!("swarm failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("calibrate") => {
            let endpoint = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| "http://localhost:11434/v1/chat/completions".into());
            let model = args
                .get(3)
                .cloned()
                .unwrap_or_else(|| "qwen2.5-coder:14b".into());
            let out_path = args
                .get(4)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("threads_profile.json"));
            let api_key = std::env::var("THREADS_API_KEY").ok();

            let ws = std::env::temp_dir().join("threads_calibrate_ws");
            let _ = std::fs::remove_dir_all(&ws);
            let backend = Arc::new(OpenAiCompatWorker::new(endpoint, model, api_key));
            match calibrate_model(backend, &ws.to_string_lossy()).await {
                Ok(prof) => {
                    prof.save(&out_path).expect("failed to save profile");
                    println!("{}", serde_json::to_string_pretty(&prof).unwrap());
                    println!("Saved profile to {}", out_path.display());
                }
                Err(e) => {
                    eprintln!("calibration failed: {e}");
                    std::process::exit(1);
                }
            }
            let _ = std::fs::remove_dir_all(&ws);
        }
        Some("mcp") => {
            let endpoint = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| "http://localhost:11434/v1/chat/completions".into());
            let model = args
                .get(3)
                .cloned()
                .unwrap_or_else(|| "qwen2.5-coder:7b".into());
            mcp::serve_stdio(endpoint, model).await;
        }
        Some(cmd) => {
            eprintln!("unknown command '{cmd}'. Use: threads bench | threads run <plan.json> [endpoint] [model] | threads mcp [endpoint] [model]");
            std::process::exit(2);
        }
    }
}

async fn run_demo_bench() {
    let ws = std::env::temp_dir().join("threads_demo_workspace");
    let _ = std::fs::remove_dir_all(&ws);

    // Smart-contract scaling probe using portable PowerShell/sh math to simulate O(N) vs O(N^2) vs O(1) cheat.
    let probe_cmd = if cfg!(windows) {
        Some(
            "$m = (Get-Content .\\mode.txt).Trim(); $n = [double]$env:THREADS_SCALE_N; \
             if ($m -eq 'linear') { Write-Output ('THREADS_TIME_MS=' + ($n * 0.05)); Write-Output ('THREADS_MEM_KB=' + [int]($n * 2)) } \
             elseif ($m -eq 'quad') { Write-Output ('THREADS_TIME_MS=' + ($n * $n * 0.001)); Write-Output ('THREADS_MEM_KB=' + [int]($n * 2)) } \
             else { Write-Output 'THREADS_TIME_MS=1.0'; Write-Output 'THREADS_MEM_KB=64' }"
                .to_string(),
        )
    } else {
        Some(
            "m=$(cat mode.txt); n=$THREADS_SCALE_N; \
             if [ \"$m\" = linear ]; then echo THREADS_TIME_MS=$((n / 20)); echo THREADS_MEM_KB=$((n * 2)); \
             elif [ \"$m\" = quad ]; then echo THREADS_TIME_MS=$((n * n / 1000)); echo THREADS_MEM_KB=$((n * 2)); \
             else echo THREADS_TIME_MS=1; echo THREADS_MEM_KB=64; fi"
                .to_string(),
        )
    };

    let plan = SwarmPlan {
        name: "threads_zero_bs_and_complexity_demo".into(),
        max_workers: 4,
        workspace_dir: ws.to_string_lossy().into_owned(),
        output_format: Default::default(),
        jobs: vec![
            JobSpec {
                id: "auth_dto".into(),
                depends_on: vec![],
                task_type: "dto_codegen".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/auth.rs".into(), "mode.txt".into()],
                read_only_files: vec!["tests/auth_test.rs".into()],
                prompt: "Implement O(N) token validator".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: Some(PerfBudget {
                    max_time_ms: 5000,
                    max_mem_kb: Some(100_000),
                    scaling_cmd: probe_cmd.clone(),
                    n_small: 100,
                    n_large: 1000,
                    min_time_complexity: Some(ComplexityClass::ON),
                    max_time_complexity: ComplexityClass::ONLogN,
                    min_space_complexity: None,
                    max_space_complexity: Some(ComplexityClass::ON),
                }),
                max_retries: 1,
            },
            JobSpec {
                id: "billing_worker".into(),
                depends_on: vec![],
                task_type: "crud_endpoint".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/billing.rs".into()],
                read_only_files: vec!["tests/billing_test.rs".into()],
                prompt: "Implement invoice summary".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            JobSpec {
                id: "bs_stub_worker".into(),
                depends_on: vec![],
                task_type: "parser".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/parser.rs".into()],
                read_only_files: vec![],
                prompt: "Implement streaming JSON parser".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            JobSpec {
                id: "ro_tamper_worker".into(),
                depends_on: vec![],
                task_type: "fix_bug".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/cache.rs".into()],
                read_only_files: vec!["tests/cache_test.rs".into()],
                prompt: "Fix LRU eviction bug".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
            JobSpec {
                id: "quadratic_blowup".into(),
                depends_on: vec![],
                task_type: "algorithm".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/dedup.rs".into(), "mode.txt".into()],
                read_only_files: vec![],
                prompt: "Deduplicate stream in O(N)".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: Some(PerfBudget {
                    max_time_ms: 5000,
                    max_mem_kb: Some(100_000),
                    scaling_cmd: probe_cmd.clone(),
                    n_small: 100,
                    n_large: 1000,
                    min_time_complexity: Some(ComplexityClass::ON),
                    max_time_complexity: ComplexityClass::ON,
                    min_space_complexity: None,
                    max_space_complexity: Some(ComplexityClass::ON),
                }),
                max_retries: 1,
            },
            JobSpec {
                id: "o1_hardcode_cheat".into(),
                depends_on: vec![],
                task_type: "checksum".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/checksum.rs".into(), "mode.txt".into()],
                read_only_files: vec![],
                prompt: "Scan all N bytes to compute checksum".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: Some(PerfBudget {
                    max_time_ms: 5000,
                    max_mem_kb: Some(100_000),
                    scaling_cmd: probe_cmd,
                    n_small: 100,
                    n_large: 1000,
                    min_time_complexity: Some(ComplexityClass::ON),
                    max_time_complexity: ComplexityClass::ON,
                    min_space_complexity: None,
                    max_space_complexity: Some(ComplexityClass::ON),
                }),
                max_retries: 1,
            },
            JobSpec {
                id: "integration_wire".into(),
                depends_on: vec!["auth_dto".into(), "billing_worker".into()],
                task_type: "wiring".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/routes.rs".into()],
                read_only_files: vec![],
                prompt: "Wire auth and billing routes after barrier".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            },
        ],
    };

    let mock_7b = Arc::new(ScriptedWorker::new("qwen2.5-coder:7b-sim", |job, _| {
        let id = job.id.clone();
        Box::pin(async move {
            // Simulate realistic parallel 7B inference latency (~120ms).
            tokio::time::sleep(Duration::from_millis(120)).await;
            let mut files = HashMap::new();
            match id.as_str() {
                "auth_dto" => {
                    files.insert("src/auth.rs".into(), "pub fn validate(n: usize) -> bool { n > 0 }".into());
                    files.insert("mode.txt".into(), "linear".into());
                }
                "billing_worker" => {
                    files.insert("src/billing.rs".into(), "pub fn total(xs: &[u64]) -> u64 { xs.iter().sum() }".into());
                }
                "bs_stub_worker" => {
                    files.insert("src/parser.rs".into(), "pub fn parse(_s: &str) { todo!(\"implement\") }".into());
                }
                "ro_tamper_worker" => {
                    files.insert("src/cache.rs".into(), "pub fn evict() {}".into());
                    files.insert("tests/cache_test.rs".into(), "// weakened test!".into());
                }
                "quadratic_blowup" => {
                    files.insert("src/dedup.rs".into(), "pub fn dedup() {}".into());
                    files.insert("mode.txt".into(), "quad".into());
                }
                "o1_hardcode_cheat" => {
                    files.insert("src/checksum.rs".into(), "pub fn checksum() -> u32 { 42 }".into());
                    files.insert("mode.txt".into(), "cheat".into());
                }
                "integration_wire" => {
                    files.insert("src/routes.rs".into(), "pub fn mount_all() {}".into());
                }
                _ => {}
            }
            Ok(WorkerOutput::Candidate {
                files,
                min_decile_logprob: Some(-0.35),
                tokens_used: 380,
            })
        })
    }));

    let kernel = ThreadKernel::new();
    let report = kernel
        .run_swarm(&plan, mock_7b)
        .await
        .expect("demo swarm failed");
    print_report(&report);
    let _ = std::fs::remove_dir_all(&ws);
}

fn print_report(r: &SwarmReport) {
    println!("\n=== Threads Swarm Report: {} ===", r.plan_name);
    println!(
        "Wall: {}ms | Sum(Jobs): {}ms | Parallel Speedup: {:.2}x | Committed: {} | Fallback: {} | Escalated: {} | Tokens: {} (fallback={})",
        r.total_wall_ms,
        r.sum_job_ms,
        r.parallelism_speedup,
        r.committed,
        r.committed_by_fallback,
        r.escalated,
        r.total_tokens,
        r.fallback_tokens
    );
    println!("{:-<112}", "");
    for t in &r.traces {
        let perf_str = match &t.perf {
            Some(p) => format!(
                "time={} space={}",
                p.estimated_time_complexity
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "-".into()),
                p.estimated_space_complexity
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "-".into()),
            ),
            None => "-".into(),
        };
        let status = match &t.outcome {
            JobOutcome::Committed => "COMMITTED".to_string(),
            JobOutcome::CommittedByFallback { worker_reason } => {
                format!("FALLBACK_COMMITTED (worker: {worker_reason})")
            }
            JobOutcome::Escalated { reason } => format!("ESCALATED ({reason})"),
        };
        println!(
            "{:<18} [{:>4}..{:>4}ms] lock={:>2}ms att={} {:<22} => {}",
            t.job_id, t.start_ms, t.end_ms, t.lock_wait_ms, t.attempts, perf_str, status
        );
    }
    println!("{:-<112}\n", "");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::{CapabilityLedger, estimate_complexity, pre_flight_check, static_anti_bs_scan};
    use crate::locks::FileLockManager;

    #[test]
    fn fenced_worker_parser_handles_raw_code_and_abstain() {
        let raw = "FILE: book_store.py\n```python\ndef total(b):\n    return 0\n```\n";
        match worker::parse_worker_response(raw, &["book_store.py".into()]).unwrap() {
            WorkerOutput::Candidate { files, .. } => {
                assert!(files["book_store.py"].contains("def total(b):"));
            }
            _ => panic!("expected candidate"),
        }
        match worker::parse_worker_response("ABSTAIN: ambiguous spec", &["a.py".into()]).unwrap() {
            WorkerOutput::Abstain { reason } => assert_eq!(reason, "ambiguous spec"),
            _ => panic!("expected abstain"),
        }
    }

    #[test]
    fn dag_detects_cycles_and_missing_deps() {
        let mk = |id: &str, deps: Vec<&str>| JobSpec {
            id: id.into(),
            depends_on: deps.into_iter().map(Into::into).collect(),
            task_type: "t".into(),
            difficulty_tier: None, high_risk: false,
            owned_files: vec!["a.rs".into()],
            read_only_files: vec![],
            prompt: "p".into(),
            visible_test_cmd: None,
            held_out_test_cmd: None,
            perf_budget: None,
            max_retries: 1,
        };
        assert!(ThreadKernel::validate_dag(&[mk("a", vec!["b"]), mk("b", vec!["a"])]).is_err());
        assert!(ThreadKernel::validate_dag(&[mk("a", vec!["ghost"])]).is_err());
        assert!(ThreadKernel::validate_dag(&[mk("a", vec![]), mk("b", vec!["a"])]).is_ok());
    }

    #[test]
    fn lease_and_anti_bs_gates_catch_cheats() {
        let mut files = HashMap::new();
        files.insert("tests/t.rs".into(), "fn fake() {}".into());
        assert!(
            FileLockManager::validate_lease(&files, &["src/a.rs".into()], &["tests/t.rs".into()])
                .is_err()
        );

        let mut bs = HashMap::new();
        bs.insert("src/a.py".into(), "def solve(x):\n    pass\n".into());
        assert!(static_anti_bs_scan(&bs).is_err());

        let mut clean = HashMap::new();
        clean.insert("src/a.py".into(), "def solve(x):\n    return x * 2\n".into());
        assert!(static_anti_bs_scan(&clean).is_ok());
    }

    #[test]
    fn complexity_estimator_classifies_scaling_curves() {
        assert_eq!(estimate_complexity(100, 1000, 10.0, 11.0).0, ComplexityClass::O1);
        assert_eq!(estimate_complexity(100, 1000, 10.0, 102.0).0, ComplexityClass::ON);
        assert_eq!(estimate_complexity(100, 1000, 10.0, 180.0).0, ComplexityClass::ONLogN);
        assert_eq!(estimate_complexity(100, 1000, 10.0, 950.0).0, ComplexityClass::ON2OrWorse);
    }

    #[test]
    fn capability_ledger_skips_hopeless_categories_in_zero_shots() {
        let ledger = CapabilityLedger::new();
        for _ in 0..3 {
            ledger.record("qwen-7b", "async_lock", false);
        }
        let job = JobSpec {
            id: "j1".into(),
            depends_on: vec![],
            task_type: "async_lock".into(),
            difficulty_tier: None, high_risk: false,
            owned_files: vec!["a.rs".into()],
            read_only_files: vec![],
            prompt: "lock".into(),
            visible_test_cmd: None,
            held_out_test_cmd: None,
            perf_budget: None,
            max_retries: 1,
        };
        assert!(pre_flight_check(&job, "qwen-7b", &ledger, None).is_err());
    }

    #[tokio::test]
    async fn calibrated_profile_and_fallback_recall_work_end_to_end() {
        assert_eq!(gate::parse_unittest_pass_ratio(".....F........\n"), Some((13, 14)));
        assert_eq!(gate::parse_unittest_pass_ratio("no dots here"), None);

        let ws = std::env::temp_dir().join("threads_fallback_recall_ws");
        let _ = std::fs::remove_dir_all(&ws);

        let prof = Arc::new(ModelProfile {
            model: "small-7b".into(),
            tier1_pass_rate: 1.0,
            tier2_pass_rate: 0.5,
            tier3_pass_rate: 0.0,
            skip_tiers: vec![3],
            min_retry_assertion_ratio: 0.5,
        });

        let small = Arc::new(ScriptedWorker::new("small-7b", |_, _| {
            Box::pin(async { panic!("small worker must be skipped in 0 shots for tier 3") })
        }));
        let big = Arc::new(ScriptedWorker::new("big-architect", |_, _| {
            Box::pin(async {
                let mut f = HashMap::new();
                f.insert("src/hard.rs".into(), "pub fn solve() -> u32 { 42 }".into());
                Ok(WorkerOutput::Candidate {
                    files: f,
                    min_decile_logprob: Some(-0.05),
                    tokens_used: 120,
                })
            })
        }));

        let plan = SwarmPlan {
            name: "fallback_test".into(),
            max_workers: 2,
            workspace_dir: ws.to_string_lossy().into_owned(),
            output_format: Default::default(),
            jobs: vec![JobSpec {
                id: "hard_job".into(),
                depends_on: vec![],
                task_type: "tier3_algo".into(),
                difficulty_tier: Some(3),
                high_risk: false,
                owned_files: vec!["src/hard.rs".into()],
                read_only_files: vec![],
                prompt: "hard".into(),
                visible_test_cmd: None,
                held_out_test_cmd: None,
                perf_budget: None,
                max_retries: 1,
            }],
        };

        let kernel = ThreadKernel::new();
        let report = kernel
            .run_swarm_with_fallback(&plan, small, Some(big), Some(prof))
            .await
            .unwrap();
        assert_eq!(report.committed, 0);
        assert_eq!(report.committed_by_fallback, 1);
        assert_eq!(report.escalated, 0);
        assert_eq!(report.fallback_tokens, 120);
        assert!(ws.join("src/hard.rs").exists());
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn leak_audit_lock_table_and_staging_cleanup() {
        let ws = std::env::temp_dir().join("threads_leak_audit_ws");
        let _ = std::fs::remove_dir_all(&ws);

        let kernel = ThreadKernel::new();
        let worker = Arc::new(ScriptedWorker::new("qwen-7b-audit", |job, _| {
            let id = job.id.clone();
            let owned = job.owned_files[0].clone();
            Box::pin(async move {
                if id.starts_with("bs_") {
                    let mut f = HashMap::new();
                    f.insert(owned, "pub fn bad() { todo!() }".into());
                    return Ok(WorkerOutput::Candidate {
                        files: f,
                        min_decile_logprob: Some(-0.2),
                        tokens_used: 50,
                    });
                }
                if id.starts_with("abstain_") {
                    return Ok(WorkerOutput::Abstain {
                        reason: "too complex".into(),
                    });
                }
                let mut f = HashMap::new();
                f.insert(owned, format!("pub fn ok_{id}() -> u32 {{ 1 }}"));
                Ok(WorkerOutput::Candidate {
                    files: f,
                    min_decile_logprob: Some(-0.1),
                    tokens_used: 50,
                })
            })
        }));

        // Run 25 waves x 4 concurrent jobs = 100 jobs touching unique paths.
        for wave in 0..25u32 {
            let plan = SwarmPlan {
                name: format!("wave_{wave}"),
                max_workers: 4,
                workspace_dir: ws.to_string_lossy().into_owned(),
                output_format: Default::default(),
                jobs: vec![
                    JobSpec {
                        id: format!("ok_{wave}_a"),
                        depends_on: vec![],
                        task_type: "dto".into(),
                        difficulty_tier: None, high_risk: false,
                        owned_files: vec![format!("src/ok_{wave}_a.rs")],
                        read_only_files: vec![],
                        prompt: "ok".into(),
                        visible_test_cmd: None,
                        held_out_test_cmd: None,
                        perf_budget: None,
                        max_retries: 0,
                    },
                    JobSpec {
                        id: format!("ok_{wave}_b"),
                        depends_on: vec![],
                        task_type: "dto".into(),
                        difficulty_tier: None, high_risk: false,
                        owned_files: vec![format!("src/ok_{wave}_b.rs")],
                        read_only_files: vec![],
                        prompt: "ok".into(),
                        visible_test_cmd: None,
                        held_out_test_cmd: None,
                        perf_budget: None,
                        max_retries: 0,
                    },
                    JobSpec {
                        id: format!("bs_{wave}"),
                        depends_on: vec![],
                        task_type: "bs".into(),
                        difficulty_tier: None, high_risk: false,
                        owned_files: vec![format!("src/bs_{wave}.rs")],
                        read_only_files: vec![],
                        prompt: "bs".into(),
                        visible_test_cmd: None,
                        held_out_test_cmd: None,
                        perf_budget: None,
                        max_retries: 0,
                    },
                    JobSpec {
                        id: format!("abstain_{wave}"),
                        depends_on: vec![],
                        task_type: "abstain".into(),
                        difficulty_tier: None, high_risk: false,
                        owned_files: vec![format!("src/ab_{wave}.rs")],
                        read_only_files: vec![],
                        prompt: "ab".into(),
                        visible_test_cmd: None,
                        held_out_test_cmd: None,
                        perf_budget: None,
                        max_retries: 0,
                    },
                ],
            };
            let report = kernel.run_swarm(&plan, worker.clone()).await.unwrap();
            assert_eq!(report.committed, 2);
            assert_eq!(report.escalated, 2);
            // Rejected/abstained files must NEVER exist in workspace.
            assert!(!ws.join(format!("src/bs_{wave}.rs")).exists());
            assert!(!ws.join(format!("src/ab_{wave}.rs")).exists());
        }

        // Leak assertions:
        assert_eq!(kernel.live_lock_count().await, 0, "file lock table leaked entries");
        assert!(!ws.join(".threads_stage").exists(), "staging directory leaked");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn leak_audit_ledger_memory_bounded() {
        let ledger = CapabilityLedger::new();
        for i in 0..2500 {
            ledger.record("qwen-7b", &format!("cat_{i}"), i % 2 == 0);
        }
        assert!(ledger.len() <= 1024, "capability ledger grew unbounded: {}", ledger.len());
    }

    #[tokio::test]
    async fn leak_audit_infinite_loop_child_killed() {
        let ws = std::env::temp_dir().join("threads_timeout_audit_ws");
        let _ = std::fs::remove_dir_all(&ws);

        let hang_cmd = if cfg!(windows) {
            "Start-Sleep -Seconds 30".to_string()
        } else {
            "sleep 30".to_string()
        };

        let plan = SwarmPlan {
            name: "timeout_kill".into(),
            max_workers: 2,
            workspace_dir: ws.to_string_lossy().into_owned(),
            output_format: Default::default(),
            jobs: vec![JobSpec {
                id: "hang_job".into(),
                depends_on: vec![],
                task_type: "loop".into(),
                difficulty_tier: None, high_risk: false,
                owned_files: vec!["src/hang.rs".into()],
                read_only_files: vec![],
                prompt: "hang".into(),
                visible_test_cmd: Some(hang_cmd),
                held_out_test_cmd: None,
                perf_budget: Some(PerfBudget {
                    max_time_ms: 200,
                    max_mem_kb: None,
                    scaling_cmd: None,
                    n_small: 10,
                    n_large: 100,
                    min_time_complexity: None,
                    max_time_complexity: ComplexityClass::ON,
                    min_space_complexity: None,
                    max_space_complexity: None,
                }),
                max_retries: 1,
            }],
        };

        let worker = Arc::new(ScriptedWorker::new("qwen-7b", |_, _| {
            Box::pin(async {
                let mut f = HashMap::new();
                f.insert("src/hang.rs".into(), "pub fn spin() {}".into());
                Ok(WorkerOutput::Candidate {
                    files: f,
                    min_decile_logprob: Some(-0.1),
                    tokens_used: 20,
                })
            })
        }));

        let kernel = ThreadKernel::new();
        let report = kernel.run_swarm(&plan, worker).await.unwrap();
        assert_eq!(report.committed, 0);
        assert_eq!(report.escalated, 1);
        assert!(report.total_wall_ms < 5_000, "hung child was not killed promptly: {}ms", report.total_wall_ms);
        match &report.traces[0].outcome {
            JobOutcome::Escalated { reason } => assert!(reason.contains("timeout_killed"), "unexpected reason: {reason}"),
            _ => panic!("expected escalation"),
        }
        assert_eq!(kernel.live_lock_count().await, 0);
        assert!(!ws.join(".threads_stage").exists());
        assert!(!ws.join("src/hang.rs").exists());
        let _ = std::fs::remove_dir_all(&ws);
    }
}
