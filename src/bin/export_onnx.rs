use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use chessimg2pos::export_graph::{Attribute, GraphBuilder};
use chessimg2pos::onnx::Result;
use chessimg2pos::preprocess::{self, BOARD_SIZE, LOCATOR_SIZE};
use chessimg2pos::training_checkpoint;
use chessimg2pos::training_model::{BoardConfig, BoardNet, LocatorConfig, LocatorNet};
use clap::Parser;
use ort::session::Session;
use tch::{Device, Tensor, nn, no_grad};

#[derive(Parser)]
#[command(about = "Export a board and locator checkpoint to ONNX")]
struct Args {
    checkpoint: PathBuf,
    #[arg(long, default_value = "export")]
    out: PathBuf,
    #[arg(long)]
    quantize: bool,
    #[arg(long, default_value_t = 17)]
    opset: i64,
    /// Compare exported models with LibTorch on images in this directory.
    #[arg(long)]
    check: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("chessimg2pos-export-onnx: error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<()> {
    if args.opset < 13 {
        return Err("this exporter requires ONNX opset 13 or later".into());
    }
    fs::create_dir_all(&args.out)?;
    let checkpoint = training_checkpoint::read_any(&args.checkpoint)?;
    let config = checkpoint.metadata;
    let locator_config = config.locator.ok_or("checkpoint has no locator")?;
    let store = nn::VarStore::new(Device::Cpu);
    let board = BoardNet::new(&(&store.root() / "board"), config.board)?;
    let locator = LocatorNet::new(&(&store.root() / "locator"), locator_config)?;
    training_checkpoint::apply(&store, &checkpoint.tensors, false)?;
    let board_path = args.out.join("board.onnx");
    let locator_path = args.out.join("locator.onnx");
    export_board(&store, config.board, args.opset, false, &board_path)?;
    export_locator(&store, locator_config, args.opset, false, &locator_path)?;

    if let Some(directory) = args.check {
        compare(&directory, &board, &locator, &board_path, &locator_path)?;
    }
    if args.quantize {
        export_board(
            &store,
            config.board,
            args.opset,
            true,
            &args.out.join("board.int8.onnx"),
        )?;
        export_locator(
            &store,
            locator_config,
            args.opset,
            true,
            &args.out.join("locator.int8.onnx"),
        )?;
    }
    let mut files = fs::read_dir(&args.out)?.collect::<std::result::Result<Vec<_>, _>>()?;
    files.sort_by_key(|file| file.file_name());
    for file in files {
        println!(
            "{:24} {:7.1} MB",
            file.file_name().to_string_lossy(),
            file.metadata()?.len() as f64 / 1e6
        );
    }
    Ok(())
}

fn export_board(
    store: &nn::VarStore,
    config: BoardConfig,
    opset: i64,
    quantize: bool,
    path: &Path,
) -> Result<()> {
    let mut graph = GraphBuilder::new("BoardNet", store, opset);
    if quantize {
        graph.enable_quantization();
    }
    graph.input("board", &[-1, 3, 256, 256]);
    graph.output("squares", &[-1, 64, 13]);
    graph.output("orientation", &[-1, 2]);
    let features = graph.backbone("board", "board.features", config.backbone)?;
    let patches = graph.conv(&features, "board.proj.0", 1, 0, 1, true)?;
    let patches = graph.gelu(&patches);
    let patches = reshape(&mut graph, &patches, &[0, config.d, 64]);
    let patches = graph.transpose(&patches, &[0, 2, 1]);
    let shape = graph.node("Shape", &[&patches], vec![]);
    let first = graph.i64s(&[0]);
    let batch = graph.node("Gather", &[&shape, &first], vec![Attribute::int("axis", 0)]);
    let cls_dims = graph.i64s(&[1, config.d]);
    let cls_shape = graph.node(
        "Concat",
        &[&batch, &cls_dims],
        vec![Attribute::int("axis", 0)],
    );
    let cls = graph.parameter("board.cls")?;
    let cls = graph.node("Expand", &[&cls, &cls_shape], vec![]);
    let tokens = graph.node("Concat", &[&cls, &patches], vec![Attribute::int("axis", 1)]);
    let pos = graph.parameter("board.pos")?;
    let mut tokens = graph.node("Add", &[&tokens, &pos], vec![]);
    for layer in 0..config.layers {
        tokens = encode(&mut graph, &tokens, config, layer)?;
    }
    let tokens = graph.layer_norm(&tokens, "board.norm", 1e-5)?;
    let square_tokens = slice(&mut graph, &tokens, 1, 1, 65);
    let first = graph.i64_scalar(0);
    let cls = graph.node(
        "Gather",
        &[&tokens, &first],
        vec![Attribute::int("axis", 1)],
    );
    let squares = graph.linear(&square_tokens, "board.square_head")?;
    let orientation = graph.linear(&cls, "board.orient_head")?;
    graph.named_node("Identity", &[&squares], &["squares"], vec![]);
    graph.named_node("Identity", &[&orientation], &["orientation"], vec![]);
    graph.write(path)
}

fn encode(
    graph: &mut GraphBuilder,
    tokens: &str,
    config: BoardConfig,
    layer: usize,
) -> Result<String> {
    let prefix = format!("board.encoder.layers.{layer}");
    let normalized = graph.layer_norm(tokens, &format!("{prefix}.norm1"), 1e-5)?;
    let qkv = graph.linear_named(
        &normalized,
        &format!("{prefix}.self_attn.in_proj_weight"),
        &format!("{prefix}.self_attn.in_proj_bias"),
    )?;
    let width = config.d / config.heads;
    let [query, key, value] = std::array::from_fn(|i| {
        let offset = i as i64 * config.d;
        let input = slice(graph, &qkv, 2, offset, offset + config.d);
        let input = reshape(graph, &input, &[0, 65, config.heads, width]);
        graph.transpose(&input, if i == 1 { &[0, 2, 3, 1] } else { &[0, 2, 1, 3] })
    });
    let logits = graph.node("MatMul", &[&query, &key], vec![]);
    let scale = graph.f32_scalar((width as f32).sqrt().recip());
    let logits = graph.node("Mul", &[&logits, &scale], vec![]);
    let attention = graph.node("Softmax", &[&logits], vec![Attribute::int("axis", -1)]);
    let attention = graph.node("MatMul", &[&attention, &value], vec![]);
    let attention = graph.transpose(&attention, &[0, 2, 1, 3]);
    let attention = reshape(graph, &attention, &[0, 65, config.d]);
    let attention = graph.linear(&attention, &format!("{prefix}.self_attn.out_proj"))?;
    let attended = graph.node("Add", &[tokens, &attention], vec![]);
    let normalized = graph.layer_norm(&attended, &format!("{prefix}.norm2"), 1e-5)?;
    let hidden = graph.linear(&normalized, &format!("{prefix}.linear1"))?;
    let hidden = graph.gelu(&hidden);
    let hidden = graph.linear(&hidden, &format!("{prefix}.linear2"))?;
    Ok(graph.node("Add", &[&attended, &hidden], vec![]))
}

fn reshape(graph: &mut GraphBuilder, input: &str, dims: &[i64]) -> String {
    let dims = graph.i64s(dims);
    graph.node("Reshape", &[input, &dims], vec![])
}

fn slice(graph: &mut GraphBuilder, input: &str, axis: i64, start: i64, end: i64) -> String {
    let start = graph.i64s(&[start]);
    let end = graph.i64s(&[end]);
    let axis = graph.i64s(&[axis]);
    graph.node("Slice", &[input, &start, &end, &axis], vec![])
}

fn export_locator(
    store: &nn::VarStore,
    config: LocatorConfig,
    opset: i64,
    quantize: bool,
    path: &Path,
) -> Result<()> {
    let mut graph = GraphBuilder::new("LocatorNet", store, opset);
    if quantize {
        graph.enable_quantization();
    }
    graph.input("image", &[-1, 3, 320, 320]);
    graph.output("box", &[-1, config.outputs]);
    let features = graph.backbone("image", "locator.features", config.backbone)?;
    let reduced = graph.conv(&features, "locator.reduce.0", 1, 0, 1, true)?;
    let reduced = graph.batch_norm(&reduced, "locator.reduce.1")?;
    let reduced = graph.node("Relu", &[&reduced], vec![]);
    let reduced = reshape(&mut graph, &reduced, &[0, 6400]);
    let hidden = graph.linear(&reduced, "locator.head.1")?;
    let hidden = graph.node("Relu", &[&hidden], vec![]);
    let hidden = graph.linear(&hidden, "locator.head.4")?;
    let sigmoid = graph.node("Sigmoid", &[&hidden], vec![]);
    let mult = graph.f32_scalar(1.2);
    let bias = graph.f32_scalar(0.1);
    let scaled = graph.node("Mul", &[&sigmoid, &mult], vec![]);
    graph.named_node("Sub", &[&scaled, &bias], &["box"], vec![]);
    graph.write(path)
}

fn compare(
    directory: &Path,
    board: &BoardNet,
    locator: &LocatorNet,
    board_path: &Path,
    locator_path: &Path,
) -> Result<()> {
    let mut files = Vec::new();
    find_images(directory, &mut files)?;
    files.sort();
    files.truncate(32);
    if files.is_empty() {
        return Err("no PNG or JPEG images for the export check".into());
    }
    let mut boards = Vec::new();
    let mut locations = Vec::new();
    for path in &files {
        let image = preprocess::load(path)?;
        let quad = preprocess::box_to_corners([
            0.0,
            0.0,
            f64::from(image.width()),
            f64::from(image.height()),
        ]);
        boards.extend(preprocess::to_array(&preprocess::board_input(
            &image, quad,
        )?));
        locations.extend(preprocess::to_array(&preprocess::letterbox(&image).0));
    }
    let n = files.len();
    let board_size = BOARD_SIZE as usize;
    let locator_size = LOCATOR_SIZE as usize;
    let board_input = Tensor::from_slice(&boards).view([
        i64::try_from(n)?,
        3,
        i64::from(BOARD_SIZE),
        i64::from(BOARD_SIZE),
    ]);
    let locator_input = Tensor::from_slice(&locations).view([
        i64::try_from(n)?,
        3,
        i64::from(LOCATOR_SIZE),
        i64::from(LOCATOR_SIZE),
    ]);
    let (squares, orientation, location) = no_grad(|| {
        let (squares, orientation) = board.forward_t(&board_input, false);
        (
            squares,
            orientation,
            locator.forward_t(&locator_input, false),
        )
    });
    chessimg2pos::onnx::initialize()?;
    let mut board_session = Session::builder()?.commit_from_file(board_path)?;
    let mut locator_session = Session::builder()?.commit_from_file(locator_path)?;
    let board_input = ort::value::Tensor::from_array(([n, 3, board_size, board_size], boards))?;
    let locator_input =
        ort::value::Tensor::from_array(([n, 3, locator_size, locator_size], locations))?;
    let board_output = board_session.run(ort::inputs! { "board" => board_input })?;
    let locator_output = locator_session.run(ort::inputs! { "image" => locator_input })?;
    let (_, actual_squares) = board_output["squares"].try_extract_tensor::<f32>()?;
    let (_, actual_orientation) = board_output["orientation"].try_extract_tensor::<f32>()?;
    let (_, actual_location) = locator_output["box"].try_extract_tensor::<f32>()?;
    let expected_squares = Vec::<f32>::try_from(squares.view([-1]))?;
    let square_error = max_difference("squares", &expected_squares, actual_squares)?;
    let orientation_error = max_difference(
        "orientation",
        &Vec::<f32>::try_from(orientation.view([-1]))?,
        actual_orientation,
    )?;
    let location_error = max_difference(
        "box",
        &Vec::<f32>::try_from(location.view([-1]))?,
        actual_location,
    )?;
    let best = |row: &[f32]| {
        row.iter().enumerate().fold(
            0,
            |best, (index, value)| if *value > row[best] { index } else { best },
        )
    };
    let agreement = expected_squares
        .as_chunks::<13>()
        .0
        .iter()
        .zip(actual_squares.as_chunks::<13>().0)
        .filter(|(expected, actual)| best(*expected) == best(*actual))
        .count();
    println!(
        "{n} images: max abs diff squares {square_error:.2e} orientation {orientation_error:.2e} locator {location_error:.2e}; argmax agree {:.4}",
        agreement as f64 / (n * 64) as f64
    );
    Ok(())
}

fn max_difference(output: &str, expected: &[f32], actual: &[f32]) -> Result<f32> {
    if expected.len() != actual.len() {
        return Err(format!(
            "{output} contains {} ONNX values, expected {}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    let mut maximum = 0.0f32;
    for (expected, actual) in expected.iter().zip(actual) {
        let difference = (expected - actual).abs();
        if !difference.is_finite() {
            return Err(format!("non-finite difference in ONNX output {output}").into());
        }
        maximum = maximum.max(difference);
    }
    Ok(maximum)
}

fn find_images(directory: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            find_images(&entry.path(), files)?;
        } else if entry
            .path()
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg"))
        {
            files.push(entry.path());
        }
    }
    Ok(())
}
