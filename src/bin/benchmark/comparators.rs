use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use chessimg2pos::onnx::Result;

const TSOJ_RUNNER: &str = r#"
import json
import sys
from PIL import Image
from chess_diagram_to_fen import get_fen

for line in sys.stdin:
    path = json.loads(line)
    try:
        with Image.open(path) as image:
            result = get_fen(img=image, game="chess", auto_rotate_image=True, auto_rotate_board=True)
        fen = result.fen if result is not None else None
    except Exception as error:
        print("ERR", path, error, file=sys.stderr)
        fen = None
    print("@@FEN " + json.dumps(fen), flush=True)
"#;

const V1_RUNNER: &str = r#"
import json
import os
import sys
from chessimg2pos import ChessPositionPredictor
from chessimg2pos.constants import DEFAULT_CLASSIFIER
from chessimg2pos.model_loader import download_pretrained_model

model = os.environ.get("CHESSIMG2POS_MODEL") or download_pretrained_model(verbose=False)
predictor = ChessPositionPredictor(model, classifier=DEFAULT_CLASSIFIER)
print("@@READY", flush=True)
for line in sys.stdin:
    path = json.loads(line)
    try:
        fen = predictor.predict_chessboard(path)["fen"]
    except Exception as error:
        print("ERR", path, error, file=sys.stderr)
        fen = None
    print("@@FEN " + json.dumps(fen), flush=True)
"#;

const FENSHOT_RUNNER: &str = include_str!("fenshot_runner.ts");

pub struct LegacyPredictor {
    child: Child,
    writer: ChildStdin,
    reader: BufReader<ChildStdout>,
}

impl LegacyPredictor {
    pub fn new() -> Result<Self> {
        let python = std::env::var_os("CHESSIMG2POS_V1_PYTHON").unwrap_or_else(|| "python".into());
        let mut child = Command::new(python)
            .args(["-c", V1_RUNNER])
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let writer = child.stdin.take().ok_or("missing v1 comparator stdin")?;
        let reader = BufReader::new(child.stdout.take().ok_or("missing v1 comparator stdout")?);
        let mut predictor = Self {
            child,
            writer,
            reader,
        };
        predictor.read_until("@@READY")?;
        Ok(predictor)
    }

    pub fn predict_batch(&mut self, paths: &[PathBuf]) -> Result<Vec<Option<String>>> {
        paths
            .iter()
            .map(|path| {
                let absolute = std::path::absolute(path)?;
                serde_json::to_writer(&mut self.writer, &absolute)?;
                writeln!(self.writer)?;
                self.writer.flush()?;
                Ok(serde_json::from_str(&self.read_until("@@FEN ")?)?)
            })
            .collect()
    }

    fn read_until(&mut self, marker: &str) -> Result<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.reader.read_line(&mut line)? == 0 {
                return Err("chessimg2pos v1 comparator stopped before sending a result".into());
            }
            if let Some(value) = line.strip_prefix(marker) {
                return Ok(value.trim_end().into());
            }
        }
    }
}

impl Drop for LegacyPredictor {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn predict(tool: &str, paths: &[PathBuf]) -> Result<Vec<Option<String>>> {
    let tools = std::env::var_os("BENCH_TOOLS").map(PathBuf::from);
    let tools =
        tools.or_else(|| std::env::home_dir().map(|home| home.join(".cache/chess-bench-tools")));
    let mut command;
    let script;
    match tool {
        "tsoj" => {
            let dir = tools
                .ok_or("cannot find the benchmark tools directory")?
                .join("tsoj");
            if !dir.join("models").is_dir() {
                return Err(format!("tsoj not set up at {}", dir.display()).into());
            }
            command = Command::new("uv");
            command
                .current_dir(dir)
                .args(["run", "--no-sync", "python", "-c", TSOJ_RUNNER])
                .env("PYTHONUTF8", "1");
        }
        "fenshot" => {
            let dir = std::path::absolute(
                tools
                    .ok_or("cannot find the benchmark tools directory")?
                    .join("fenshot"),
            )?;
            let tsx = dir.join("node_modules/tsx/dist/cli.mjs");
            if !tsx.is_file() {
                return Err(format!("fenshot not set up at {}", dir.display()).into());
            }
            script = tempfile::Builder::new()
                .prefix("benchmark-")
                .suffix(".ts")
                .tempfile_in(&dir)?;
            script.as_file().write_all(FENSHOT_RUNNER.as_bytes())?;
            command = Command::new("node");
            command.current_dir(&dir).arg(tsx).arg(script.path());
        }
        _ => return Err(format!("unknown benchmark tool {tool}").into()),
    }

    let mut input = Vec::new();
    for path in paths {
        let absolute = std::path::absolute(path)?;
        serde_json::to_writer(&mut input, &absolute)?;
        input.push(b'\n');
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut writer = child.stdin.take().ok_or("missing comparator stdin")?;
    let output = std::thread::scope(|scope| -> Result<_> {
        let write = scope.spawn(move || writer.write_all(&input));
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(format!(
                "{tool} exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        write
            .join()
            .map_err(|_| "comparator input thread failed")??;
        Ok(output)
    })?;
    let stdout = std::str::from_utf8(&output.stdout)?;
    let predictions = stdout
        .lines()
        .filter_map(|line| line.strip_prefix("@@FEN "))
        .map(serde_json::from_str)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if predictions.len() != paths.len() {
        return Err(format!(
            "{tool} returned {} results for {} images",
            predictions.len(),
            paths.len()
        )
        .into());
    }
    Ok(predictions)
}
