//! Run the board reader and optional board locator with ONNX Runtime.

use std::error::Error;
use std::ffi::OsString;
use std::path::Path;
use std::time::{Duration, Instant};

use image::RgbImage;
use ort::session::{Session, SessionOutputs};
use ort::value::Tensor;

use crate::postprocess::{Corners, PIECE_CLASSES, Prediction, SQUARES, decode_logits};
use crate::preprocess::{self, BOARD_SIZE, LOCATOR_SIZE};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub fn initialize() -> Result<()> {
    let library = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            OsString::from(format!(
                "{}onnxruntime{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            ))
        });
    ort::init_from(library)?.commit();
    Ok(())
}

pub struct Predictor {
    board: Session,
    locator: Option<Session>,
    legality: bool,
}

impl Predictor {
    /// Open a directory containing board.onnx and, optionally, locator.onnx.
    pub fn from_directory(directory: &Path, legality: bool) -> Result<Self> {
        let board = directory.join("board.onnx");
        let locator = directory.join("locator.onnx");
        Self::new(
            &board,
            locator.is_file().then_some(locator.as_path()),
            legality,
        )
    }

    pub fn new(board: &Path, locator: Option<&Path>, legality: bool) -> Result<Self> {
        Self::open(board, locator, legality, None)
    }

    /// Open both models with an explicit number of CPU inference threads.
    pub fn with_intra_threads(
        board: &Path,
        locator: &Path,
        legality: bool,
        threads: usize,
    ) -> Result<Self> {
        Self::open(board, Some(locator), legality, Some(threads))
    }

    fn open(
        board: &Path,
        locator: Option<&Path>,
        legality: bool,
        threads: Option<usize>,
    ) -> Result<Self> {
        let cuda = match std::env::var("CHESSIMG2POS_ONNX_DEVICE").as_deref() {
            Ok("cuda") => true,
            Ok("cpu" | "") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("CHESSIMG2POS_ONNX_DEVICE must be cpu or cuda".into()),
        };
        let threads = match (threads, std::env::var("CHESSIMG2POS_ONNX_THREADS")) {
            (Some(threads), _) => Some(threads),
            (None, Err(std::env::VarError::NotPresent)) => None,
            (None, Ok(value)) => Some(
                value
                    .parse::<usize>()
                    .map_err(|_| "CHESSIMG2POS_ONNX_THREADS must be a positive integer")?,
            ),
            (None, Err(error)) => return Err(error.into()),
        };
        if threads.is_some_and(|count| !(1..=i32::MAX as usize).contains(&count)) {
            return Err("ONNX thread count must be between 1 and 2147483647".into());
        }
        initialize()?;
        let open_session = |path: &Path| -> Result<Session> {
            let mut builder = Session::builder()?;
            if let Some(threads) = threads {
                builder = builder
                    .with_intra_threads(threads)?
                    .with_intra_op_spinning(false)?;
            }
            if cuda {
                builder = builder.with_execution_providers([ort::ep::CUDA::default()
                    .build()
                    .error_on_failure()])?;
            }
            Ok(builder.commit_from_file(path)?)
        };
        let board = open_session(board)?;
        let locator = locator.map(open_session).transpose()?;
        Ok(Self {
            board,
            locator,
            legality,
        })
    }

    pub fn predict_path(&mut self, path: &Path) -> Result<Prediction> {
        let image = preprocess::load(path)?;
        self.predict(&image, None)
    }

    pub fn predict(&mut self, image: &RgbImage, corners: Option<Corners>) -> Result<Prediction> {
        self.predict_one(image, corners, &mut None)
    }

    /// Return the prediction and time spent inside the model calls.
    pub fn predict_path_timed(&mut self, path: &Path) -> Result<(Prediction, Duration)> {
        let image = preprocess::load(path)?;
        let mut model_time = Some(Duration::ZERO);
        let prediction = self.predict_one(&image, None, &mut model_time)?;
        Ok((prediction, model_time.unwrap_or_default()))
    }

    fn predict_one(
        &mut self,
        image: &RgbImage,
        corners: Option<Corners>,
        model_time: &mut Option<Duration>,
    ) -> Result<Prediction> {
        let corners = corners.map(|quad| [quad]);
        self.predict_batch_inner(
            std::slice::from_ref(image),
            corners.as_ref().map(<[_; 1]>::as_slice),
            model_time,
        )?
        .into_iter()
        .next()
        .ok_or_else(|| "board model returned no predictions".into())
    }

    pub fn predict_batch(
        &mut self,
        images: &[RgbImage],
        corners: Option<&[Corners]>,
    ) -> Result<Vec<Prediction>> {
        self.predict_batch_inner(images, corners, &mut None)
    }

    fn predict_batch_inner(
        &mut self,
        images: &[RgbImage],
        corners: Option<&[Corners]>,
        model_time: &mut Option<Duration>,
    ) -> Result<Vec<Prediction>> {
        if images.is_empty() {
            return Err("need at least one image".into());
        }
        if images.iter().any(|image| image.is_empty()) {
            return Err("image dimensions must be positive".into());
        }
        let located;
        let corners = match corners {
            Some(corners) if corners.len() == images.len() => corners,
            Some(_) => return Err("provide one quadrilateral per image".into()),
            None => {
                located = self.locate_inner(images, model_time)?;
                &located
            }
        };
        let mut batch = Vec::with_capacity(batch_elements(images.len(), BOARD_SIZE)?);
        for (image, &quad) in images.iter().zip(corners) {
            preprocess::append_array(&preprocess::board_input(image, quad)?, &mut batch);
        }
        let tensor = input_tensor(batch, images.len(), BOARD_SIZE)?;
        let outputs = run_model(&mut self.board, "board", tensor, model_time)?;
        let (squares_shape, squares) = output_tensor(&outputs, "squares")?;
        let (orientation_shape, orientations) = output_tensor(&outputs, "orientation")?;
        let count = i64::try_from(images.len())?;
        if squares_shape != [count, 64, 13] || orientation_shape != [count, 2] {
            return Err(
                "board model must return [N, 64, 13] squares and [N, 2] orientation".into(),
            );
        }

        let predictions = squares
            .as_chunks::<{ SQUARES * PIECE_CLASSES }>()
            .0
            .iter()
            .zip(orientations.as_chunks::<2>().0)
            .zip(corners)
            .map(|((board, &orientation), &quad)| {
                decode_logits(board, orientation, quad, self.legality)
            })
            .collect();
        Ok(predictions)
    }

    pub fn locate(&mut self, images: &[RgbImage]) -> Result<Vec<Corners>> {
        self.locate_inner(images, &mut None)
    }

    fn locate_inner(
        &mut self,
        images: &[RgbImage],
        model_time: &mut Option<Duration>,
    ) -> Result<Vec<Corners>> {
        let Some(locator) = &mut self.locator else {
            return Ok(images
                .iter()
                .map(|image| {
                    preprocess::box_to_corners([
                        0.0,
                        0.0,
                        f64::from(image.width()),
                        f64::from(image.height()),
                    ])
                })
                .collect());
        };
        let initial = run_locator(locator, images.iter(), model_time)?;
        let (crops, offsets): (Vec<_>, Vec<_>) = images
            .iter()
            .zip(initial)
            .map(|(image, quad)| preprocess::refine_crop(image, quad))
            .unzip();
        let refined = run_locator(locator, crops.iter(), model_time)?;
        Ok(refined
            .into_iter()
            .zip(offsets)
            .zip(images)
            .map(|((quad, [ox, oy]), image)| {
                preprocess::refine_board_grid(image, quad.map(|[x, y]| [x + ox, y + oy]))
            })
            .collect())
    }
}

fn run_model<'s>(
    session: &'s mut Session,
    input: &str,
    tensor: Tensor<f32>,
    model_time: &mut Option<Duration>,
) -> Result<SessionOutputs<'s>> {
    let start = model_time.as_ref().map(|_| Instant::now());
    let outputs = session.run(ort::inputs! { input => tensor })?;
    if let (Some(start), Some(elapsed)) = (start, model_time) {
        *elapsed += start.elapsed();
    }
    Ok(outputs)
}

fn input_tensor(batch: Vec<f32>, count: usize, side: u32) -> Result<Tensor<f32>> {
    Ok(Tensor::from_array((
        [count, 3, side as usize, side as usize],
        batch,
    ))?)
}

fn batch_elements(count: usize, side: u32) -> Result<usize> {
    let side = side as usize;
    count
        .checked_mul(3 * side * side)
        .ok_or_else(|| "input batch is too large".into())
}

fn output_tensor<'a>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
) -> Result<(&'a [i64], &'a [f32])> {
    let value = outputs
        .get(name)
        .ok_or_else(|| format!("missing ONNX output {name}"))?;
    let (shape, values) = value.try_extract_tensor::<f32>()?;
    Ok((shape, values))
}

fn run_locator<'a>(
    locator: &mut Session,
    images: impl ExactSizeIterator<Item = &'a RgbImage>,
    model_time: &mut Option<Duration>,
) -> Result<Vec<Corners>> {
    let count = images.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut batch = Vec::with_capacity(batch_elements(count, LOCATOR_SIZE)?);
    let mut lengths = Vec::with_capacity(count);
    for image in images {
        let (square, length) = preprocess::letterbox(image);
        preprocess::append_array(&square, &mut batch);
        lengths.push(length);
    }
    let tensor = input_tensor(batch, count, LOCATOR_SIZE)?;
    let outputs = run_model(locator, "image", tensor, model_time)?;
    let (shape, values) = output_tensor(&outputs, "box")?;
    let count = i64::try_from(count)?;
    let width = match shape {
        [n, 4] if *n == count => 4,
        [n, 8] if *n == count => 8,
        _ => return Err("locator model must return [N, 4] boxes or [N, 8] corners".into()),
    };

    Ok(values
        .chunks_exact(width)
        .zip(lengths)
        .map(|(row, side)| {
            let coord = |index: usize| f64::from(row[index] * side as f32);
            if width == 4 {
                preprocess::box_to_corners([coord(0), coord(1), coord(2), coord(3)])
            } else {
                std::array::from_fn(|i| [coord(i * 2), coord(i * 2 + 1)])
            }
        })
        .collect())
}
