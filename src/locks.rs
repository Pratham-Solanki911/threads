use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::Instant;
use tokio::sync::{Mutex, RwLock};

/// OS-style per-file RwLock manager.
/// - Locks are ONLY acquired during short transactional commits (never across LLM inference).
/// - Always acquired in canonical sorted path order to guarantee deadlock freedom.
/// - Stores `Weak<RwLock<()>>` so idle file entries are automatically reclaimed (zero memory leak
///   in long-running MCP server sessions).
#[derive(Default)]
pub struct FileLockManager {
    table: Mutex<HashMap<PathBuf, Weak<RwLock<()>>>>,
}

impl FileLockManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of currently live (held) file locks — used by leak-audit tests.
    #[cfg(test)]
    pub async fn live_lock_count(&self) -> usize {
        let mut map = self.table.lock().await;
        map.retain(|_, w| w.strong_count() > 0);
        map.len()
    }

    /// Verify that a worker's proposed file writes stay strictly inside `owned_files`
    /// and never touch any `read_only_files` or escape the workspace via `..`.
    pub fn validate_lease(
        proposed_files: &HashMap<String, String>,
        owned_files: &[String],
        read_only_files: &[String],
    ) -> Result<(), String> {
        let owned: HashSet<&str> = owned_files.iter().map(|s| s.as_str()).collect();
        let ro: HashSet<&str> = read_only_files.iter().map(|s| s.as_str()).collect();

        for path in proposed_files.keys() {
            if path.contains("..") || Path::new(path).is_absolute() {
                return Err(format!("lease_violation: unsafe path '{path}'"));
            }
            if ro.contains(path.as_str()) {
                return Err(format!(
                    "lease_violation: attempted write to READ-ONLY file '{path}'"
                ));
            }
            if !owned.contains(path.as_str()) {
                return Err(format!(
                    "lease_violation: file '{path}' is outside owned_files lease"
                ));
            }
        }
        Ok(())
    }

    async fn get_lock(&self, path: &Path) -> Arc<RwLock<()>> {
        let mut map = self.table.lock().await;
        // Opportunistic prune keeps map bounded O(active_locks) with zero background threads.
        if map.len() > 64 {
            map.retain(|_, w| w.strong_count() > 0);
        }
        if let Some(existing) = map.get(path).and_then(Weak::upgrade) {
            return existing;
        }
        let arc = Arc::new(RwLock::new(()));
        map.insert(path.to_path_buf(), Arc::downgrade(&arc));
        arc
    }

    /// Atomically commit verified files to `workspace_dir` under sorted per-file write locks.
    /// Returns lock wait duration in milliseconds.
    pub async fn commit_files(
        &self,
        workspace_dir: &Path,
        files: &HashMap<String, String>,
    ) -> Result<u64, String> {
        let mut sorted_paths: Vec<&String> = files.keys().collect();
        sorted_paths.sort();

        // Acquire all write locks in deterministic canonical order (deadlock-free).
        let wait_start = Instant::now();
        let mut locks = Vec::with_capacity(sorted_paths.len());
        for rel in &sorted_paths {
            locks.push(self.get_lock(Path::new(rel)).await);
        }
        let mut guards = Vec::with_capacity(locks.len());
        for lock in &locks {
            guards.push(lock.write().await);
        }
        let lock_wait_ms = wait_start.elapsed().as_millis() as u64;

        for rel in sorted_paths {
            let full = workspace_dir.join(rel);
            if let Some(parent) = full.parent() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .map_err(|e| format!("commit mkdir failed for {rel}: {e}"))?;
            }
            tokio::fs::write(&full, &files[rel])
                .await
                .map_err(|e| format!("commit write failed for {rel}: {e}"))?;
        }

        drop(guards);
        drop(locks);
        Ok(lock_wait_ms)
    }
}
