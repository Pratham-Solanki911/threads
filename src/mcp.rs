use crate::contract::SwarmPlan;
use crate::scheduler::ThreadKernel;
use crate::worker::OpenAiCompatWorker;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Lightweight JSON-RPC 2.0 stdio MCP server exposing `run_contract_swarm` so any frontier
/// coding agent can invoke Threads + a local 7B-8B coder swarm as a subagent tool.
pub async fn serve_stdio(default_endpoint: String, default_model: String) {
    let kernel = ThreadKernel::new();
    let api_key = std::env::var("THREADS_API_KEY").ok();

    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = write_json_line(&mut stdout, &err).await;
                continue;
            }
        };

        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");

        // JSON-RPC notifications have no `id` and expect no reply.
        if req.get("id").is_none() {
            continue;
        }

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "threads", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": [{
                        "name": "run_contract_swarm",
                        "description": "Execute a typed DAG of coding contracts in parallel on a specialized small coder model (e.g. qwen2.5-coder:7b) with RO/RW file locks, Zero-BS static checks, visible+held-out test gates, and empirical time/space complexity verification.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "plan": { "type": "object", "description": "SwarmPlan JSON object" },
                                "endpoint": { "type": "string", "description": "Optional OpenAI-compatible chat completions URL" },
                                "model": { "type": "string", "description": "Optional worker model name" }
                            },
                            "required": ["plan"]
                        }
                    }]
                }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(Value::Null);
                let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
                if tool_name != "run_contract_swarm" {
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": format!("unknown tool '{tool_name}'") }
                    })
                } else {
                    let args = params.get("arguments").cloned().unwrap_or(Value::Null);
                    let endpoint = args
                        .get("endpoint")
                        .and_then(Value::as_str)
                        .map(String::from)
                        .unwrap_or_else(|| default_endpoint.clone());
                    let model = args
                        .get("model")
                        .and_then(Value::as_str)
                        .map(String::from)
                        .unwrap_or_else(|| default_model.clone());

                    match serde_json::from_value::<SwarmPlan>(
                        args.get("plan").cloned().unwrap_or(Value::Null),
                    ) {
                        Ok(plan) => {
                            let worker = Arc::new(OpenAiCompatWorker::new(
                                endpoint,
                                model,
                                api_key.clone(),
                            ));
                            match kernel.run_swarm(&plan, worker).await {
                                Ok(report) => json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "content": [{
                                            "type": "text",
                                            "text": serde_json::to_string_pretty(&report).unwrap_or_default()
                                        }]
                                    }
                                }),
                                Err(e) => json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "isError": true,
                                        "content": [{ "type": "text", "text": e }]
                                    }
                                }),
                            }
                        }
                        Err(e) => json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32602, "message": format!("invalid plan: {e}") }
                        }),
                    }
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };

        if write_json_line(&mut stdout, &resp).await.is_err() {
            break;
        }
    }
}

async fn write_json_line(stdout: &mut tokio::io::Stdout, val: &Value) -> std::io::Result<()> {
    let mut s = serde_json::to_string(val).unwrap_or_default();
    s.push('\n');
    stdout.write_all(s.as_bytes()).await?;
    stdout.flush().await
}
