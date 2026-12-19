use anyhow::Result;
use serde_json::{json, Value};
use std::io::{BufRead, Write};

#[cfg(feature = "gui")]
pub(super) mod http;

const VERSION: &str = "2025-11-25";
const HTTP_VERSIONS: &[&str] = &[VERSION, "2025-06-18", "2025-03-26"];

pub(super) fn serve(
    input: impl BufRead,
    mut output: impl Write,
    transcribe: impl Fn(&str) -> Result<String>,
) -> Result<()> {
    let mut initialized = false;
    for line in input.lines() {
        let response = match serde_json::from_str::<Value>(&line?) {
            Ok(message) => respond(&message, &mut initialized, &transcribe),
            Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
        };
        if let Some(response) = response {
            serde_json::to_writer(&mut output, &response)?;
            writeln!(output)?;
            output.flush()?;
        }
    }
    Ok(())
}

fn respond(
    message: &Value,
    initialized: &mut bool,
    transcribe: &impl Fn(&str) -> Result<String>,
) -> Option<Value> {
    let id = message.get("id");
    let method = message["method"].as_str();
    if message["jsonrpc"] != "2.0"
        || method.is_none()
        || id.is_some_and(|id| !(id.is_string() || id.is_i64() || id.is_u64()))
    {
        return Some(error(&Value::Null, -32600, "Invalid Request"));
    }
    let id = id?;
    let params = &message["params"];
    let result = match method {
        Some("ping") => json!({}),
        Some("initialize") if !*initialized => {
            let Some(requested) = params["protocolVersion"].as_str() else {
                return Some(error(id, -32602, "Expected protocolVersion"));
            };
            let version = if HTTP_VERSIONS.contains(&requested) || requested == "2024-11-05" {
                requested
            } else {
                VERSION
            };
            *initialized = true;
            json!({
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "speech-desktop", "version": env!("CARGO_PKG_VERSION")}
            })
        }
        _ if !*initialized => return Some(error(id, -32002, "Server not initialized")),
        Some("tools/list") => json!({
            "tools": [{
                "name": "transcribe",
                "description": "Transcribe a local audio file and return the punctuated transcript.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string", "minLength": 1, "description": "Path to a local audio file. Use an absolute path."}
                    },
                    "required": ["file"],
                    "additionalProperties": false
                }
            }]
        }),
        Some("tools/call") => {
            if params["name"] != "transcribe" {
                return Some(error(id, -32602, "Unknown tool"));
            }
            let arguments = params["arguments"].as_object();
            let file = arguments
                .filter(|args| args.len() == 1)
                .and_then(|args| args.get("file"))
                .and_then(Value::as_str)
                .filter(|file| !file.is_empty());
            let Some(file) = file else {
                return Some(error(id, -32602, "Expected a non-empty file path"));
            };
            let (text, is_error) = match transcribe(file) {
                Ok(text) => (text, false),
                Err(error) => (format!("{error:#}"), true),
            };
            json!({"content": [{"type": "text", "text": text}], "isError": is_error})
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stdio_returns_transcript_and_recovers_after_a_tool_error() {
        let input = r#"
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"transcribe","arguments":{"file":"missing.wav"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"transcribe","arguments":{"file":"запись.wav"}}}
"#;
        let mut output = Vec::new();
        serve(
            input.trim_start().as_bytes(),
            &mut output,
            |file| match file {
                "запись.wav" => Ok("Первая строка.\nВторая строка.".into()),
                _ => anyhow::bail!("file not found"),
            },
        )
        .unwrap();
        let responses: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect();
        assert_eq!(responses.len(), 4);
        assert_eq!(responses[0]["result"]["protocolVersion"], VERSION);
        assert_eq!(responses[1]["result"]["tools"][0]["name"], "transcribe");
        assert_eq!(responses[2]["result"]["isError"], true);
        assert_eq!(responses[3]["id"], 4);
        assert_eq!(
            responses[3]["result"]["content"][0]["text"],
            "Первая строка.\nВторая строка."
        );
    }
}
