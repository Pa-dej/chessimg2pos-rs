use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use chessimg2pos::fen;
use chessimg2pos::onnx::Result;
use chessimg2pos::weights::Predictor;
use chessimg2pos::{preprocess, weights};
use clap::Parser;
use serde::{Deserialize, Serialize};

#[path = "benchmark/comparators.rs"]
mod comparators;

#[derive(Parser)]
#[command(about = "Benchmark chessboard recognition on labelled suites")]
struct Args {
    #[arg(long, required = true, num_args = 1..)]
    suites: Vec<PathBuf>,
    #[arg(long, default_value = "chessimg2pos", num_args = 1..)]
    tools: Vec<String>,
    #[arg(long, allow_negative_numbers = true)]
    limit: Option<isize>,
    #[arg(long, default_value = "bench_results")]
    out: PathBuf,
}

#[derive(Deserialize)]
struct Label {
    id: String,
    image: PathBuf,
    fen: String,
    #[serde(default = "white")]
    orientation: String,
}

fn white() -> String {
    "white".into()
}

#[derive(Serialize)]
struct Score {
    exact: bool,
    orientation_ok: bool,
    squares: usize,
    pred: Option<String>,
}

#[derive(Serialize)]
struct Summary {
    n: usize,
    exact: f64,
    squares: f64,
    orientation: f64,
    ms: f64,
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("chessimg2pos-benchmark: error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<()> {
    fs::create_dir_all(&args.out)?;
    let mut summaries = BTreeMap::new();
    for tool in &args.tools {
        let mut predictor = if tool == "chessimg2pos" {
            Some(weights::load_predictor(None, true)?)
        } else {
            None
        };
        let mut legacy = (tool == "chessimg2pos_v1")
            .then(comparators::LegacyPredictor::new)
            .transpose()?;
        for suite in &args.suites {
            let name = suite
                .components()
                .next_back()
                .ok_or("suite needs a name")?
                .as_os_str()
                .to_string_lossy();
            let rows = load_suite(suite, args.limit)?;
            if rows.is_empty() {
                return Err(format!("suite {name} has no images").into());
            }
            let paths: Vec<_> = rows.iter().map(|row| suite.join(&row.image)).collect();
            let start = Instant::now();
            let predictions = match (&mut predictor, &mut legacy) {
                (Some(predictor), _) => predict_batch(predictor, &paths)?,
                (_, Some(predictor)) => predictor.predict_batch(&paths)?,
                _ => comparators::predict(tool, &paths)?,
            };
            let elapsed = start.elapsed();
            let key = format!("{tool}__{name}");
            let mut writer = BufWriter::new(File::create(args.out.join(format!("{key}.jsonl")))?);
            let (mut exact, mut squares, mut orientation) = (0, 0, 0);
            for (row, raw) in rows.iter().zip(predictions) {
                let score = score(raw.as_deref(), row);
                exact += usize::from(score.exact);
                squares += score.squares;
                orientation += usize::from(score.orientation_ok);
                #[derive(Serialize)]
                struct Record<'a> {
                    id: &'a str,
                    truth: &'a str,
                    orientation: &'a str,
                    raw: Option<String>,
                    #[serde(flatten)]
                    score: Score,
                }
                serde_json::to_writer(
                    &mut writer,
                    &Record {
                        id: &row.id,
                        truth: &row.fen,
                        orientation: &row.orientation,
                        raw,
                        score,
                    },
                )?;
                writeln!(writer)?;
            }
            writer.flush()?;
            let n = rows.len();
            let denominator = n as f64;
            let stats = Summary {
                n,
                exact: 100.0 * exact as f64 / denominator,
                squares: 100.0 * squares as f64 / (64.0 * denominator),
                orientation: 100.0 * orientation as f64 / denominator,
                ms: 1000.0 * elapsed.as_secs_f64() / denominator,
            };
            println!(
                "{tool:14} {name:16} n={n:5} exact={:5.1}% squares={:5.1}% oriented={:5.1}% {:.0} ms/img",
                stats.exact, stats.squares, stats.orientation, stats.ms,
            );
            summaries.insert((tool.clone(), name.into_owned()), stats);
        }
    }
    write_summary(&args, &summaries)
}

fn load_suite(path: &Path, limit: Option<isize>) -> Result<Vec<Label>> {
    let mut labels: Vec<Label> = Vec::new();
    for line in BufReader::new(File::open(path.join("manifest.jsonl"))?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            labels.push(serde_json::from_str(&line)?);
        }
    }
    labels.sort_by(|first, second| first.id.cmp(&second.id));
    match limit {
        Some(limit) if limit < 0 => {
            labels.truncate(labels.len().saturating_sub(limit.unsigned_abs()))
        }
        Some(limit) if limit > 0 => labels.truncate(limit as usize),
        _ => {}
    }
    Ok(labels)
}

fn predict_batch(predictor: &mut Predictor, paths: &[PathBuf]) -> Result<Vec<Option<String>>> {
    let mut predictions = Vec::with_capacity(paths.len());
    for paths in paths.chunks(64) {
        let images = paths
            .iter()
            .map(|path| preprocess::load(path))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        predictions.extend(
            predictor
                .predict_batch(&images)?
                .into_iter()
                .map(|prediction| Some(prediction.fen)),
        );
    }
    Ok(predictions)
}

fn score(raw: Option<&str>, truth: &Label) -> Score {
    let pred = raw.and_then(normalize);
    let Some(placement) = &pred else {
        return Score {
            exact: false,
            orientation_ok: false,
            squares: 0,
            pred,
        };
    };
    let as_drawn = if truth.orientation == "white" {
        truth.fen.clone()
    } else {
        fen::flip(&truth.fen)
    };
    Score {
        exact: placement == &truth.fen || placement == &as_drawn,
        orientation_ok: placement == &truth.fen,
        squares: matching_squares(placement, &truth.fen)
            .max(matching_squares(placement, &as_drawn)),
        pred,
    }
}

fn normalize(raw: &str) -> Option<String> {
    let placement = fen::expand(&raw.split_whitespace().next()?.replace('-', "/"));
    let mut rows = placement.split('/');
    if rows.clone().count() == 8
        && rows
            .all(|row| row.len() == 8 && row.bytes().all(|symbol| fen::CLASSES.contains(&symbol)))
    {
        Some(fen::compress(&placement))
    } else {
        None
    }
}

fn matching_squares(first: &str, second: &str) -> usize {
    fen::expand(first)
        .chars()
        .filter(|&symbol| symbol != '/')
        .zip(fen::expand(second).chars().filter(|&symbol| symbol != '/'))
        .filter(|(left, right)| left == right)
        .count()
}

fn write_summary(args: &Args, summaries: &BTreeMap<(String, String), Summary>) -> Result<()> {
    let keyed: BTreeMap<_, _> = summaries
        .iter()
        .map(|((tool, suite), stats)| (format!("{tool}__{suite}"), stats))
        .collect();
    let mut file = BufWriter::new(File::create(args.out.join("summary.json"))?);
    serde_json::to_writer_pretty(&mut file, &keyed)?;
    file.flush()?;
    let suites: BTreeSet<_> = summaries.keys().map(|(_, suite)| suite.as_str()).collect();
    let column_names: Vec<_> = suites.iter().copied().collect();
    println!("\nExact boards (%)\n");
    println!("| tool | {} |", column_names.join(" | "));
    println!("{}|", "|---".repeat(suites.len() + 1));
    for tool in &args.tools {
        let cells: Vec<_> = suites
            .iter()
            .map(|&suite| {
                summaries
                    .get(&(tool.clone(), suite.into()))
                    .map_or_else(|| "-".into(), |stats| format!("{:.1}", stats.exact))
            })
            .collect();
        println!("| {tool} | {} |", cells.join(" | "));
    }
    Ok(())
}
