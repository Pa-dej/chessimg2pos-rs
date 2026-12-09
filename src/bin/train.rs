use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use chessimg2pos::onnx::Result;
use chessimg2pos::training_checkpoint::{self, Metadata};
use chessimg2pos::training_data::TrainingExample;
use chessimg2pos::training_model::{Backbone, BoardConfig, BoardNet, LocatorConfig, LocatorNet};
use chessimg2pos::training_workers::BatchStream;
use chessimg2pos::{fen, legacy_checkpoint, preprocess, torch_predictor};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use tch::{Device, Kind, Reduction, Tensor, nn, no_grad};

#[derive(Parser)]
#[command(about = "Train the board reader and locator")]
struct Args {
    #[arg(long, required = true)]
    sampler: Vec<String>,
    #[arg(long, num_args = 0..)]
    eval: Vec<PathBuf>,
    #[arg(long, num_args = 0..)]
    val: Vec<PathBuf>,
    #[arg(long, default_value_t = 60_000)]
    steps: usize,
    #[arg(long, default_value_t = 64)]
    batch: usize,
    #[arg(long, default_value_t = 0.0004)]
    lr: f64,
    #[arg(long, default_value_t = 10)]
    workers: usize,
    #[arg(long)]
    backbone: Option<Backbone>,
    #[arg(long, default_value_t = 5000)]
    eval_every: usize,
    #[arg(long, default_value = "runs/v2")]
    out: PathBuf,
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Load model weights and start a new learning-rate schedule.
    #[arg(long)]
    fresh_schedule: bool,
    #[arg(long, default_value_t = 0)]
    seed: i64,
    #[arg(long)]
    corners: bool,
    #[arg(long, default_value_t = 1500)]
    warmup: usize,
    /// Use CPU even when CUDA is available.
    #[arg(long)]
    cpu: bool,
    /// Start with random weights for the feature extractors.
    #[arg(long)]
    no_pretrained: bool,
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("chessimg2pos-train: error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<()> {
    if args.batch == 0 || args.eval_every == 0 || !args.lr.is_finite() || args.lr <= 0.0 {
        return Err("batch, eval interval and learning rate must be positive".into());
    }
    fs::create_dir_all(&args.out)?;
    tch::manual_seed(args.seed);
    let device = if args.cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available()
    };
    let store = nn::VarStore::new(device);
    let saved = args
        .resume
        .as_deref()
        .map(training_checkpoint::read_any)
        .transpose()?;
    let mut board_config = saved
        .as_ref()
        .map_or_else(BoardConfig::default, |value| value.metadata.board);
    if let Some(backbone) = args.backbone {
        board_config.backbone = backbone;
    }
    let locator_config = LocatorConfig {
        outputs: if args.corners { 8 } else { 4 },
        ..LocatorConfig::default()
    };
    let board = BoardNet::new(&(&store.root() / "board"), board_config)?;
    let locator = LocatorNet::new(&(&store.root() / "locator"), locator_config)?;
    let mut optimizer = AdamW::new(&store);
    let mut step = 0;
    if let Some(saved) = saved {
        let resize = saved
            .metadata
            .locator
            .is_some_and(|config| config.outputs != locator_config.outputs);
        training_checkpoint::apply(&store, &saved.tensors, resize)?;
        if !args.fresh_schedule && !resize {
            if let Some(state) = saved.optimizer {
                optimizer.restore(&state, saved.metadata.step, device)?;
                step = saved.metadata.step;
            }
        }
    } else if !args.no_pretrained {
        load_pretrained(&store, "board", board_config.backbone)?;
        load_pretrained(&store, "locator", locator_config.backbone)?;
    }
    let mut log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(args.out.join("log.jsonl"))?;
    let mut best = -1.0;
    let mut seen = 0;
    let mut stats = [0.0; 4];
    let mut stat_count = 0;
    let start = Instant::now();
    if step < args.steps {
        let seed = i128::from(args.seed) + i128::try_from(step)?;
        let mut stream =
            BatchStream::new(&args.sampler, seed, args.workers, args.batch, args.corners)?;
        while step < args.steps {
            let examples = stream.next_batch()?;
            let count = examples.len();
            let [xb, ysq, yori, xl, ybox] = make_batch(examples, device, locator_config.outputs)?;
            let lr = args.lr * learning_rate_factor(step, args.warmup, args.steps);
            optimizer.zero_grad();
            let (squares, orientation) = board.forward_t(&xb, true);
            let locations = locator.forward_t(&xl, true);
            let sq = squares.view([-1, 13]).cross_entropy_loss(
                &ysq.view([-1]),
                None::<&Tensor>,
                Reduction::Mean,
                -100,
                0.02,
            );
            let ori = orientation.cross_entropy_for_logits(&yori);
            let loc = locations.smooth_l1_loss(&ybox, Reduction::Mean, 0.01);
            let loss: Tensor = &sq + 0.3 * &ori + 5.0 * &loc;
            loss.backward();
            optimizer.update(lr)?;
            step += 1;
            seen += count;
            let accuracy = squares
                .argmax(-1, false)
                .eq_tensor(&ysq)
                .all_dim(1, false)
                .to_kind(Kind::Float)
                .mean(Kind::Float);
            for (sum, value) in stats.iter_mut().zip([sq, ori, loc, accuracy]) {
                *sum += f64::try_from(value)?;
            }
            stat_count += 1;
            if step % 200 == 0 {
                let [sq, ori, loc, board_acc] = stats.map(|value| value / f64::from(stat_count));
                let entry = json!({
                    "step": step, "sq": sq, "ori": ori, "loc": loc, "board_acc": board_acc,
                    "img_s": seen as f64 / start.elapsed().as_secs_f64(), "lr": lr
                });
                println!("{entry}");
                log_entry(&mut log, &entry)?;
                stats = [0.0; 4];
                stat_count = 0;
            }
            if step % args.eval_every == 0 || step == args.steps {
                let metadata = Metadata::new(board_config, Some(locator_config), step);
                training_checkpoint::write(
                    &args.out.join("last.zip"),
                    metadata,
                    &store,
                    Some(&optimizer.snapshot()),
                )?;
                if !args.val.is_empty() {
                    let scores = evaluate(&board, &locator, &args.val, None, device)?;
                    let score =
                        scores.values().map(|value| value[0]).sum::<f64>() / scores.len() as f64;
                    println!("VAL {step} {}", serde_json::to_string(&scores)?);
                    log_entry(
                        &mut log,
                        &json!({"step": step, "val": scores, "val_score": score}),
                    )?;
                    if score > best {
                        best = score;
                        training_checkpoint::write(
                            &args.out.join("best.zip"),
                            metadata,
                            &store,
                            None,
                        )?;
                        println!("new best {score:.3}");
                    }
                }
                if !args.eval.is_empty() {
                    let scores = evaluate(&board, &locator, &args.eval, Some(500), device)?;
                    println!("EVAL {step} {}", serde_json::to_string(&scores)?);
                    log_entry(&mut log, &json!({"step": step, "eval": scores}))?;
                }
            }
        }
    }
    let final_path = args.out.join("final.zip");
    training_checkpoint::write(
        &final_path,
        Metadata::new(board_config, Some(locator_config), step),
        &store,
        None,
    )?;
    println!("saved {}", final_path.display());
    Ok(())
}

fn make_batch(
    examples: Vec<TrainingExample>,
    device: Device,
    locator_width: i64,
) -> Result<[Tensor; 5]> {
    let count = i64::try_from(examples.len())?;
    let (mut boards, mut classes, mut orientation, mut locations, mut targets) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for example in examples {
        boards.extend(example.board);
        classes.extend(example.squares);
        orientation.push(example.orientation);
        locations.extend(example.locator);
        targets.extend_from_slice(example.target.as_ref());
    }
    let board = i64::from(preprocess::BOARD_SIZE);
    let locator = i64::from(preprocess::LOCATOR_SIZE);
    Ok([
        Tensor::from_slice(&boards)
            .view([count, 3, board, board])
            .to_device(device),
        Tensor::from_slice(&classes)
            .view([count, 64])
            .to_device(device),
        Tensor::from_slice(&orientation).to_device(device),
        Tensor::from_slice(&locations)
            .view([count, 3, locator, locator])
            .to_device(device),
        Tensor::from_slice(&targets)
            .view([count, locator_width])
            .to_device(device),
    ])
}

fn learning_rate_factor(step: usize, warmup: usize, total: usize) -> f64 {
    let factor = if step < warmup {
        step as f64 / warmup as f64
    } else {
        let progress = (step - warmup) as f64 / (total - warmup) as f64;
        0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
    };
    factor.max(0.01)
}

fn log_entry(log: &mut File, entry: &Value) -> Result<()> {
    writeln!(log, "{entry}")?;
    log.flush()?;
    Ok(())
}

struct Parameter {
    name: String,
    weight: Tensor,
    first: Tensor,
    second: Tensor,
    rate: f64,
}

struct AdamW {
    parameters: Vec<Parameter>,
    step: usize,
}

impl AdamW {
    fn new(store: &nn::VarStore) -> Self {
        let mut parameters: Vec<_> = store
            .variables()
            .into_iter()
            .filter(|(_, weight)| weight.requires_grad())
            .map(|(name, weight)| Parameter {
                rate: if name.starts_with("board.features.") {
                    0.5
                } else {
                    1.0
                },
                first: weight.zeros_like(),
                second: weight.zeros_like(),
                name,
                weight,
            })
            .collect();
        parameters.sort_by(|first, second| first.name.cmp(&second.name));
        Self {
            parameters,
            step: 0,
        }
    }

    fn zero_grad(&mut self) {
        for parameter in &mut self.parameters {
            parameter.weight.zero_grad();
        }
    }

    fn update(&mut self, rate: f64) -> Result<()> {
        self.step += 1;
        let correction_first = 1.0 - 0.9f64.powf(self.step as f64);
        let correction_second = (1.0 - 0.999f64.powf(self.step as f64)).sqrt();
        no_grad(|| {
            let norms: Vec<_> = self
                .parameters
                .iter()
                .filter_map(|parameter| {
                    let grad = parameter.weight.grad();
                    grad.defined().then(|| grad.norm())
                })
                .collect();
            if norms.is_empty() {
                return Err("training step produced no gradients".into());
            }
            let norm = f64::try_from(Tensor::stack(&norms, 0).norm())?;
            let clip = (2.0 / (norm + 1e-6)).min(1.0);
            for parameter in &mut self.parameters {
                let grad = parameter.weight.grad();
                if !grad.defined() {
                    continue;
                }
                let grad = grad * clip;
                let rate = rate * parameter.rate;
                parameter.first = parameter.first.lerp(&grad, 0.1);
                parameter.second = &parameter.second * 0.999 + grad.square() * 0.001;
                let denom = parameter.second.sqrt() / correction_second + 1e-8;
                let weight = &parameter.weight * (1.0 - 0.05 * rate)
                    - &parameter.first / denom * (rate / correction_first);
                parameter.weight.f_copy_(&weight)?;
            }
            Ok(())
        })
    }

    fn snapshot(&self) -> Vec<(String, Tensor)> {
        self.parameters
            .iter()
            .flat_map(|parameter| {
                [
                    (
                        format!("first.{}", parameter.name),
                        parameter.first.shallow_clone(),
                    ),
                    (
                        format!("second.{}", parameter.name),
                        parameter.second.shallow_clone(),
                    ),
                ]
            })
            .collect()
    }

    fn restore(
        &mut self,
        tensors: &HashMap<String, Tensor>,
        step: usize,
        device: Device,
    ) -> Result<()> {
        self.step = step;
        for parameter in &mut self.parameters {
            for (prefix, target) in [
                ("first", &mut parameter.first),
                ("second", &mut parameter.second),
            ] {
                let name = format!("{prefix}.{}", parameter.name);
                let source = tensors
                    .get(&name)
                    .ok_or_else(|| format!("optimizer state is missing {name}"))?;
                if source.size() != parameter.weight.size() {
                    return Err(format!("invalid optimizer shape for {name}").into());
                }
                *target = source.to_device(device);
            }
        }
        Ok(())
    }
}

fn load_pretrained(store: &nn::VarStore, prefix: &str, backbone: Backbone) -> Result<()> {
    let (file, hash) = match backbone {
        Backbone::ConvnextTiny => ("convnext_tiny-983f1562.pth", "983f1562"),
        Backbone::Resnet18 => ("resnet18-f37072fd.pth", "f37072fd"),
        Backbone::Resnet34 => ("resnet34-b627a593.pth", "b627a593"),
    };
    let path = pretrained_file(file, hash)?;
    let state = legacy_checkpoint::load_state_dict(&path)?;
    let prefix = format!("{prefix}.features.");
    no_grad(|| {
        for (name, mut weight) in store.variables() {
            let Some(name) = name.strip_prefix(&prefix) else {
                continue;
            };
            let key = if backbone == Backbone::ConvnextTiny {
                format!("features.{name}")
            } else {
                let (section, rest) = name.split_once('.').ok_or("invalid ResNet tensor name")?;
                let section = match section {
                    "0" => "conv1",
                    "1" => "bn1",
                    "4" => "layer1",
                    "5" => "layer2",
                    "6" => "layer3",
                    "7" => "layer4",
                    _ => return Err(format!("unknown ResNet feature section {section}").into()),
                };
                format!("{section}.{rest}")
            };
            let tensor = state
                .get(&key)
                .ok_or_else(|| format!("pretrained weights are missing {key}"))?;
            weight.f_copy_(tensor)?;
        }
        Ok(())
    })
}

fn pretrained_file(filename: &str, hash: &str) -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    use std::io::{self, Read};

    let cache = std::env::var_os("TORCH_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".cache/torch")))
        .ok_or("cannot find the pretrained weights cache")?
        .join("hub/checkpoints");
    fs::create_dir_all(&cache)?;
    let target = cache.join(filename);
    if target.is_file() {
        return Ok(target);
    }
    let mut temporary = tempfile::NamedTempFile::new_in(&cache)?;
    let url = format!("https://download.pytorch.org/models/{filename}");
    let mut response = ureq::get(&url).call()?;
    io::copy(
        &mut response.body_mut().as_reader(),
        temporary.as_file_mut(),
    )?;
    let mut input = File::open(temporary.path())?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0; 128 * 1024];
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if !format!("{:x}", digest.finalize()).starts_with(hash) {
        return Err(format!("pretrained weights failed SHA-256 verification: {url}").into());
    }
    temporary.persist(&target)?;
    Ok(target)
}

fn evaluate(
    board: &BoardNet,
    locator: &LocatorNet,
    suites: &[PathBuf],
    limit: Option<usize>,
    device: Device,
) -> Result<BTreeMap<String, [f64; 2]>> {
    #[derive(Deserialize)]
    struct Label {
        id: String,
        image: PathBuf,
        fen: String,
        orientation: Option<String>,
    }

    let mut scores = BTreeMap::new();
    for suite in suites {
        let mut rows: Vec<Label> = Vec::new();
        for line in BufReader::new(File::open(suite.join("manifest.jsonl"))?).lines() {
            let line = line?;
            if !line.trim().is_empty() {
                rows.push(serde_json::from_str(&line)?);
            }
        }
        rows.sort_by(|first, second| first.id.cmp(&second.id));
        if let Some(limit) = limit {
            rows.truncate(limit);
        }
        if rows.is_empty() {
            return Err(format!("empty suite {}", suite.display()).into());
        }
        let (mut exact, mut oriented) = (0, 0);
        for chunk in rows.chunks(64) {
            let images = chunk
                .iter()
                .map(|row| preprocess::load(&suite.join(&row.image)))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let predictions =
                torch_predictor::predict_batch(board, Some(locator), &images, device, true)?;
            for (label, prediction) in chunk.iter().zip(predictions) {
                let orientation_ok = prediction.fen == label.fen;
                let drawn_ok = label.orientation.as_deref().unwrap_or("white") != "white"
                    && prediction.fen == fen::flip(&label.fen);
                exact += usize::from(orientation_ok || drawn_ok);
                oriented += usize::from(orientation_ok);
            }
        }
        let score = [exact, oriented]
            .map(|count| (10_000.0 * count as f64 / rows.len() as f64).round_ties_even() / 100.0);
        let name = suite
            .components()
            .next_back()
            .ok_or("invalid suite path")?
            .as_os_str()
            .to_string_lossy();
        scores.insert(name.into_owned(), score);
    }
    Ok(scores)
}
