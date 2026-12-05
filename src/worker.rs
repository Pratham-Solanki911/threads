use crate::contract::{JobSpec, WorkerOutput};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Pluggable worker backend (local Ollama/vLLM/SGLang 7B coder, or scripted benchmark mock).
pub trait WorkerBackend: Send + Sync {
    fn model_name(&self) -> &str;
    fn execute<'a>(
        &'a self,
        job: &'a JobSpec,
        retry_feedback: Option<&'a str>,
    ) -> BoxFuture<'a, Result<WorkerOutput, String>>;
}

/// Calls any OpenAI-compatible local/remote server (vLLM, SGLang, llama.cpp, Ollama `/v1/chat/completions`).
pub struct OpenAiCompatWorker {
    client: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    model: String,
}

impl OpenAiCompatWorker {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>, api_key: Option<String>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .expect("failed to build reqwest client");
        Self {
            client,
            endpoint: endpoint.into(),
            api_key,
            model: model.into(),
        }
    }
}

#[derive(Deserialize)]
struct ChatResp {
    choices: Vec<ChatChoice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Usage {
    total_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
    logprobs: Option<LogprobsBlock>,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

#[derive(Deserialize)]
struct LogprobsBlock {
    content: Option<Vec<TokenLogprob>>,
}

#[derive(Deserialize)]
struct TokenLogprob {
    logprob: f64,
}

/// Parse raw fenced code blocks (`FILE: path\n```lang\n...\n````) or single-file fenced block.
/// Eliminates JSON string-escaping syntax bugs on 7B-8B coding models.
pub fn parse_worker_response(raw: &str, owned_files: &[String]) -> Result<WorkerOutput, String> {
    let trimmed = raw.trim();
    if let Some(reason) = trimmed.strip_prefix("ABSTAIN:") {
        return Ok(WorkerOutput::Abstain {
            reason: reason.trim().to_string(),
        });
    }

    let mut files = HashMap::new();
    let lines: Vec<&str> = trimmed.lines().collect();
    let mut i = 0usize;
    let mut pending_path: Option<String> = None;

    while i < lines.len() {
        let line = lines[i].trim();
        if let Some(rest) = line.strip_prefix("FILE:") {
            let p = rest.trim().trim_matches('`').to_string();
            if !p.is_empty() {
                pending_path = Some(p);
            }
            i += 1;
            continue;
        }
        if line.starts_with("```") {
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                body.push(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            let target = pending_path.take().or_else(|| {
                if owned_files.len() == 1 {
                    Some(owned_files[0].clone())
                } else {
                    None
                }
            });
            if let Some(path) = target {
                files.insert(path, body.join("\n") + "\n");
            }
            continue;
        }
        i += 1;
    }

    if files.is_empty() {
        return Err("worker output contained no fenced code blocks".into());
    }

    Ok(WorkerOutput::Candidate {
        files,
        min_decile_logprob: None,
        tokens_used: 0,
    })
}

fn compute_min_decile_logprob(lp: Option<&LogprobsBlock>) -> Option<f64> {
    let mut vals: Vec<f64> = lp?
        .content
        .as_ref()?
        .iter()
        .map(|t| t.logprob)
        .filter(|v| v.is_finite())
        .collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = (vals.len() / 10).max(1);
    Some(vals[..k].iter().sum::<f64>() / k as f64)
}

impl WorkerBackend for OpenAiCompatWorker {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn execute<'a>(
        &'a self,
        job: &'a JobSpec,
        retry_feedback: Option<&'a str>,
    ) -> BoxFuture<'a, Result<WorkerOutput, String>> {
        Box::pin(async move {
            let system = if retry_feedback.is_none() {
                "You are a precision coding worker thread. Output complete, runnable source code in raw fenced code blocks.\n\
                 Format each file as:\nFILE: <filename>\n```python\n<complete source>\n```\n\
                 Rules: NEVER write TODO/pass stubs, NEVER edit read-only test files, and output ONLY the file block(s) with no extra prose. \
                 If the contract is genuinely contradictory, reply with a single line: ABSTAIN: <reason>."
            } else {
                "You are a precision coding worker thread fixing a failing unit test.\n\
                 Analyze the exact traceback below, fix the bug in your previous code, and output the COMPLETE corrected file as:\n\
                 FILE: <filename>\n```python\n<complete corrected source>\n```\n\
                 Do NOT abstain on retry — output the complete fixed code block with no extra prose."
            };

            let mut user_msg = format!(
                "Owned files (RW): {:?}\nRead-only test files (RO): {:?}\n\nContract:\n{}",
                job.owned_files, job.read_only_files, job.prompt
            );
            if let Some(fb) = retry_feedback {
                user_msg.push_str(&format!("\n\n{fb}"));
            }

            let body = json!({
                "model": self.model,
                "temperature": 0.1,
                "logprobs": true,
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user_msg }
                ]
            });

            let mut req = self.client.post(&self.endpoint).json(&body);
            if let Some(key) = &self.api_key {
                req = req.bearer_auth(key);
            }

            let resp = req
                .send()
                .await
                .map_err(|e| format!("worker http error: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("worker http status {}", resp.status()));
            }

            let parsed: ChatResp = resp
                .json()
                .await
                .map_err(|e| format!("worker json decode error: {e}"))?;
            let choice = parsed
                .choices
                .first()
                .ok_or_else(|| "worker returned empty choices".to_string())?;
            let raw = choice
                .message
                .content
                .as_deref()
                .ok_or_else(|| "worker returned empty message content".to_string())?;
            let min_decile = compute_min_decile_logprob(choice.logprobs.as_ref());
            let tokens = parsed.usage.and_then(|u| u.total_tokens).unwrap_or(0);

            match parse_worker_response(raw, &job.owned_files)? {
                WorkerOutput::Candidate { files, .. } => Ok(WorkerOutput::Candidate {
                    files,
                    min_decile_logprob: min_decile,
                    tokens_used: tokens,
                }),
                WorkerOutput::Abstain { reason } => Ok(WorkerOutput::Abstain { reason }),
            }
        })
    }
}

type HandlerFn = dyn Fn(&JobSpec, Option<&str>) -> BoxFuture<'static, Result<WorkerOutput, String>>
    + Send
    + Sync;

/// Deterministic scripted worker for unit tests and local scheduler/gate benchmarks.
pub struct ScriptedWorker {
    name: String,
    handler: Arc<HandlerFn>,
}

impl ScriptedWorker {
    pub fn new<F>(name: impl Into<String>, f: F) -> Self
    where
        F: Fn(&JobSpec, Option<&str>) -> BoxFuture<'static, Result<WorkerOutput, String>>
            + Send
            + Sync
            + 'static,
    {
        Self {
            name: name.into(),
            handler: Arc::new(f),
        }
    }
}

impl WorkerBackend for ScriptedWorker {
    fn model_name(&self) -> &str {
        &self.name
    }

    fn execute<'a>(
        &'a self,
        job: &'a JobSpec,
        retry_feedback: Option<&'a str>,
    ) -> BoxFuture<'a, Result<WorkerOutput, String>> {
        (self.handler)(job, retry_feedback)
    }
}
