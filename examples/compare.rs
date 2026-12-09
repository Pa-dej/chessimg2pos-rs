use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use chessimg2pos::onnx::{Predictor, Result};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let models = args.next().ok_or("expected model directory")?;
    let image = args.next().ok_or("expected image path")?;
    let threads: usize = args
        .next()
        .ok_or("expected CPU thread count")?
        .to_string_lossy()
        .parse()?;
    if threads == 0 {
        return Err("CPU thread count must be positive".into());
    }
    let models = Path::new(&models);
    let mut predictor = Predictor::with_intra_threads(
        &models.join("board.onnx"),
        &models.join("locator.onnx"),
        true,
        threads,
    )?;
    let image = Path::new(&image);
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{}", ort::info())?;
    stdout.flush()?;

    for request in io::stdin().lock().lines() {
        request?;
        let start = Instant::now();
        let (result, model_time) = predictor.predict_path_timed(image)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let model_ms = model_time.as_secs_f64() * 1_000.0;
        writeln!(stdout, "{elapsed_ms}\t{model_ms}\t{}", result.fen)?;
        stdout.flush()?;
    }
    Ok(())
}
