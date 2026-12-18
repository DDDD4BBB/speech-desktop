use crate::{backend, mcp, run, Job, Source};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    ffi::{OsStr, OsString},
    io::{self, Write},
    path::Path,
    sync::atomic::AtomicBool,
};

const HELP: &str = "Usage: speech-cli [--headless] <command>
       speech-desktop [--headless] <command>

Commands:
  --mcp [<backend> <device> <model>]
  models <backend>
  transcribe <backend> <device> <model> <file> [batch|stream] [context-ms]

MCP defaults to openvino CPU rnnt and uses batch mode.
Backends: openvino, vulkan, rocm, cuda
The default mode is batch. The default context is the first context listed for the mode.
Successful commands emit one JSON value to stdout. Errors go to stderr.";

/// Runs a headless command using the process standard streams.
///
/// # Errors
/// Returns argument, recognition or stream I/O errors.
pub fn run_cli(args: &[OsString]) -> Result<()> {
    let args = match args {
        [flag, rest @ ..] if flag == "--headless" => rest,
        _ => args,
    };
    if let [flag, config @ ..] = args {
        if flag == "--mcp" {
            let (name, device, model) = match config {
                [] => ("openvino", "CPU", "rnnt"),
                [name, device, model] => (text(name)?, text(device)?, text(model)?),
                _ => bail!("expected --mcp [<backend> <device> <model>]"),
            };
            let backend = backend(name, device).context("unknown backend; see --help")?;
            return mcp::serve(io::stdin().lock(), io::stdout().lock(), |file| {
                let report = transcribe(
                    backend.as_ref(),
                    device,
                    model,
                    Path::new(file),
                    false,
                    None,
                )?;
                Ok(report["e2e"]
                    .as_str()
                    .context("missing transcript")?
                    .to_owned())
            });
        }
    }

    let stdout = io::stdout();
    let mut out = stdout.lock();
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        writeln!(out, "{HELP}")?;
        return Ok(());
    }

    let result = execute(args)?;
    serde_json::to_writer(&mut out, &result)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn execute(args: &[OsString]) -> Result<Value> {
    match args {
        [command, name] if command == "models" => {
            let models = backend(text(name)?, "")
                .context("unknown backend; see --help")?
                .models()?;
            Ok(Value::Array(
                models
                    .into_iter()
                    .map(|model| {
                        json!({
                            "id": model.id,
                            "batch_contexts": model.batch_contexts,
                            "stream_contexts": model.stream_contexts,
                        })
                    })
                    .collect(),
            ))
        }
        [command, name, device, model, file, options @ ..]
            if command == "transcribe" && options.len() <= 2 =>
        {
            let streaming = match options.first().map(|value| text(value)).transpose()? {
                None | Some("batch") => false,
                Some("stream") => true,
                Some(_) => bail!("expected mode batch or stream"),
            };
            let context = options
                .get(1)
                .map(|value| text(value)?.parse::<u32>().context("invalid context in ms"))
                .transpose()?;
            let device = text(device)?;
            let model_id = text(model)?;
            let backend = backend(text(name)?, device).context("unknown backend; see --help")?;
            transcribe(
                backend.as_ref(),
                device,
                model_id,
                Path::new(file),
                streaming,
                context,
            )
        }
        _ => bail!("invalid arguments\n{HELP}"),
    }
}

fn transcribe(
    backend: &dyn speech_api::Backend,
    device: &str,
    model_id: &str,
    file: &Path,
    streaming: bool,
    context: Option<u32>,
) -> Result<Value> {
    ensure!(file.is_file(), "not a local file: {}", file.display());
    let model = backend
        .models()?
        .into_iter()
        .find(|model| model.id == model_id)
        .with_context(|| format!("model {model_id:?} is not installed; use models"))?;
    let contexts = if streaming {
        &model.stream_contexts
    } else {
        &model.batch_contexts
    };
    let context = context.or_else(|| contexts.first().copied());
    let context = context
        .filter(|value| contexts.contains(value))
        .with_context(|| {
            format!("unsupported context or mode; available contexts: {contexts:?}")
        })?;

    let scratch = tempfile::tempdir().context("create temporary output directory")?;
    let job = Job {
        source: Source::File(file.to_owned()),
        model,
        context,
        streaming,
        output: scratch.path().join("transcript.txt"),
    };
    run(backend, device, job, &AtomicBool::new(false), |_, _| {})
}

fn text(value: &OsStr) -> Result<&str> {
    value.to_str().context("expected a UTF-8 argument")
}
