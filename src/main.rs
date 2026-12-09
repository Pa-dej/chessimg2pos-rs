use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use chessimg2pos::weights;
use clap::Parser;

#[derive(Parser)]
#[command(name = "chessimg2pos", version, about = "Chess image to FEN")]
struct Args {
    #[arg(value_name = "IMAGE", required = true)]
    images: Vec<PathBuf>,
    /// Print full results as JSON lines.
    #[arg(long)]
    json: bool,
    /// ONNX model directory or model checkpoint.
    #[arg(long, value_name = "PATH")]
    weights: Option<PathBuf>,
    /// Skip corrections for impossible piece placements.
    #[arg(long)]
    no_legality: bool,
    /// Also print a Lichess analysis URL.
    #[arg(long)]
    lichess: bool,
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("chessimg2pos: error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> chessimg2pos::onnx::Result<bool> {
    let mut predictor = weights::load_predictor(args.weights, !args.no_legality)?;
    let mut stdout = io::stdout().lock();
    let mut failed = false;
    for path in &args.images {
        let prediction = match predictor.predict_path(path) {
            Ok(prediction) => prediction,
            Err(error) => {
                eprintln!("{}: error: {error}", path.display());
                failed = true;
                continue;
            }
        };
        if args.json {
            #[derive(serde::Serialize)]
            struct Line<'a> {
                image: std::borrow::Cow<'a, str>,
                #[serde(flatten)]
                prediction: chessimg2pos::postprocess::Prediction,
            }
            serde_json::to_writer(
                &mut stdout,
                &Line {
                    image: path.to_string_lossy(),
                    prediction,
                },
            )?;
            writeln!(stdout)?;
            continue;
        }
        if args.images.len() > 1 {
            write!(stdout, "{}\t", path.display())?;
        }
        write!(stdout, "{}", prediction.fen)?;
        if args.lichess {
            write!(
                stdout,
                "\thttps://lichess.org/analysis/{}",
                prediction.fen.replace(' ', "_")
            )?;
        }
        writeln!(stdout)?;
    }
    Ok(failed)
}
