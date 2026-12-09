//! Run the board reader and optional board locator from a native model.

use std::path::Path;

use image::RgbImage;
use tch::{Device, Tensor, nn, no_grad};

use crate::legacy_checkpoint::{Result, validate_board_dimensions};
use crate::postprocess::{Corners, PIECE_CLASSES, Prediction, SQUARES, decode_logits};
use crate::preprocess::{self, BOARD_SIZE, LOCATOR_SIZE};
use crate::training_checkpoint;
use crate::training_model::{BoardNet, LocatorNet};

pub struct TorchPredictor {
    board: BoardNet,
    locator: Option<LocatorNet>,
    device: Device,
    legality: bool,
}

impl TorchPredictor {
    pub fn from_checkpoint(path: &Path, legality: bool) -> Result<Self> {
        let checkpoint = training_checkpoint::read_any(path)?;
        validate_board_dimensions(checkpoint.metadata.board, &checkpoint.tensors)?;
        let device = Device::cuda_if_available();
        let store = nn::VarStore::new(device);
        let board = BoardNet::new(&(&store.root() / "board"), checkpoint.metadata.board)?;
        let locator = checkpoint
            .metadata
            .locator
            .map(|config| LocatorNet::new(&(&store.root() / "locator"), config))
            .transpose()?;
        let variables = store.variables();
        for (name, tensor) in &checkpoint.tensors {
            let tracked = name.ends_with(".num_batches_tracked") && tensor.size().is_empty();
            if !variables.contains_key(name) && !tracked {
                return Err(format!("unexpected checkpoint tensor: {name}").into());
            }
        }
        training_checkpoint::apply(&store, &checkpoint.tensors, false)?;
        Ok(Self {
            board,
            locator,
            device,
            legality,
        })
    }

    pub fn predict_path(&self, path: &Path) -> Result<Prediction> {
        self.predict(&preprocess::load(path)?, None)
    }

    pub fn predict_batch(
        &self,
        images: &[RgbImage],
        corners: Option<&[Corners]>,
    ) -> Result<Vec<Prediction>> {
        predict_with_corners(
            &self.board,
            self.locator.as_ref(),
            images,
            corners,
            self.device,
            self.legality,
        )
    }

    pub fn predict(&self, image: &RgbImage, corners: Option<Corners>) -> Result<Prediction> {
        let corners = corners.map(|quad| [quad]);
        self.predict_batch(
            std::slice::from_ref(image),
            corners.as_ref().map(<[_; 1]>::as_slice),
        )?
        .into_iter()
        .next()
        .ok_or_else(|| "board model returned no predictions".into())
    }
}

pub fn predict_batch(
    board: &BoardNet,
    locator: Option<&LocatorNet>,
    images: &[RgbImage],
    device: Device,
    legality: bool,
) -> Result<Vec<Prediction>> {
    predict_with_corners(board, locator, images, None, device, legality)
}

fn predict_with_corners(
    board: &BoardNet,
    locator: Option<&LocatorNet>,
    images: &[RgbImage],
    corners: Option<&[Corners]>,
    device: Device,
    legality: bool,
) -> Result<Vec<Prediction>> {
    if images.is_empty() || images.iter().any(|image| image.is_empty()) {
        return Err("need at least one image with positive dimensions".into());
    }
    no_grad(|| {
        let located;
        let corners = match corners {
            Some(corners) if corners.len() == images.len() => corners,
            Some(_) => return Err("provide one quadrilateral per image".into()),
            None => {
                located = locate(locator, images, device)?;
                &located
            }
        };
        let mut batch = Vec::new();
        for (image, &quad) in images.iter().zip(corners) {
            batch.extend(preprocess::to_array(&preprocess::board_input(image, quad)?));
        }
        let inputs = input_tensor(&batch, images.len(), BOARD_SIZE, device)?;
        let (squares, orientations) = board.forward_t(&inputs, false);
        let squares = values(&squares)?;
        let orientations = values(&orientations)?;
        Ok(squares
            .as_chunks::<{ SQUARES * PIECE_CLASSES }>()
            .0
            .iter()
            .zip(orientations.as_chunks::<2>().0)
            .zip(corners)
            .map(|((board, &orientation), &quad)| decode_logits(board, orientation, quad, legality))
            .collect())
    })
}

fn locate(
    locator: Option<&LocatorNet>,
    images: &[RgbImage],
    device: Device,
) -> Result<Vec<Corners>> {
    let Some(locator) = locator else {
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
    let initial = run_locator(locator, images, device)?;
    let (crops, offsets): (Vec<_>, Vec<_>) = images
        .iter()
        .zip(initial)
        .map(|(image, quad)| preprocess::refine_crop(image, quad))
        .unzip();
    let refined = run_locator(locator, &crops, device)?;
    Ok(refined
        .into_iter()
        .zip(offsets)
        .zip(images)
        .map(|((quad, [ox, oy]), image)| {
            preprocess::refine_board_grid(image, quad.map(|[x, y]| [x + ox, y + oy]))
        })
        .collect())
}

fn run_locator(locator: &LocatorNet, images: &[RgbImage], device: Device) -> Result<Vec<Corners>> {
    let mut batch = Vec::new();
    let mut lengths = Vec::with_capacity(images.len());
    for image in images {
        let (square, length) = preprocess::letterbox(image);
        batch.extend(preprocess::to_array(&square));
        lengths.push(length);
    }
    let inputs = input_tensor(&batch, images.len(), LOCATOR_SIZE, device)?;
    let output = locator.forward_t(&inputs, false);
    let count = i64::try_from(images.len())?;
    let width = match output.size().as_slice() {
        [n, 4] if *n == count => 4,
        [n, 8] if *n == count => 8,
        _ => return Err("locator model must return [N, 4] boxes or [N, 8] corners".into()),
    };
    Ok(values(&output)?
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

fn input_tensor(batch: &[f32], count: usize, side: u32, device: Device) -> Result<Tensor> {
    let count = i64::try_from(count)?;
    let side = i64::from(side);
    Ok(Tensor::f_from_slice(batch)?
        .f_reshape([count, 3, side, side])?
        .f_to_device(device)?)
}

fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(Vec::<f32>::try_from(
        tensor.f_to_device(Device::Cpu)?.f_reshape([-1])?,
    )?)
}
