//! Prepare browser images and decode ONNX outputs in WebAssembly.

mod arcade;

use chessimg2pos::fen;
use chessimg2pos::postprocess::{self, Corners, PIECE_CLASSES, SQUARES};
use chessimg2pos::preprocess::{self, BOARD_SIZE, LOCATOR_SIZE};
use image::{Rgb, RgbImage};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn board_size() -> u32 {
    BOARD_SIZE
}

#[wasm_bindgen]
pub fn locator_size() -> u32 {
    LOCATOR_SIZE
}

#[wasm_bindgen]
pub fn locator_tensor(rgba: &[u8], width: u32, height: u32) -> Result<Vec<f32>, JsError> {
    let image = rgb(rgba, width, height)?;
    Ok(preprocess::to_array(&preprocess::letterbox(&image).0))
}

#[wasm_bindgen]
pub struct ClassifierInput {
    crop: RgbImage,
    corners: Corners,
}

#[wasm_bindgen]
impl ClassifierInput {
    pub fn tensor(&self) -> Vec<f32> {
        preprocess::to_array(&self.crop)
    }

    pub fn arcade_placement(&self) -> Option<String> {
        arcade::placement(&self.crop)
    }

    pub fn board_corners(&self) -> Vec<f64> {
        self.corners.into_iter().flatten().collect()
    }
}

#[wasm_bindgen]
pub fn classifier_input(
    rgba: &[u8],
    width: u32,
    height: u32,
    quad: &[f64],
) -> Result<ClassifierInput, JsError> {
    let image = rgb(rgba, width, height)?;
    let corners = preprocess::refine_board_grid(&image, corners(quad)?);
    let crop = preprocess::board_input(&image, corners).map_err(JsError::new)?;
    Ok(ClassifierInput { crop, corners })
}

#[wasm_bindgen]
pub fn refine_region(width: u32, height: u32, quad: &[f64]) -> Result<Vec<u32>, JsError> {
    Ok(preprocess::refine_region(width, height, corners(quad)?).into())
}

#[wasm_bindgen]
pub fn decode_logits(
    squares: &[f32],
    orientation: &[f32],
    quad: &[f64],
) -> Result<String, JsError> {
    let invalid = |_| JsError::new("Unexpected board model output shapes.");
    let squares: &[f32; SQUARES * PIECE_CLASSES] = squares.try_into().map_err(invalid)?;
    let orientation: [f32; 2] = orientation.try_into().map_err(invalid)?;
    let prediction = postprocess::decode_logits(squares, orientation, corners(quad)?, true);
    serde_json::to_string(&prediction).map_err(|error| JsError::new(&error.to_string()))
}

#[wasm_bindgen]
pub fn expand_fen(placement: &str) -> String {
    fen::expand(placement)
}

fn corners(values: &[f64]) -> Result<Corners, JsError> {
    let values: &[f64; 8] = values
        .try_into()
        .map_err(|_| JsError::new("Expected four board corners."))?;
    Ok(std::array::from_fn(|i| [values[i * 2], values[i * 2 + 1]]))
}

fn rgb(rgba: &[u8], width: u32, height: u32) -> Result<RgbImage, JsError> {
    let size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4));
    if width == 0 || height == 0 || size != Some(rgba.len()) {
        return Err(JsError::new(
            "Image dimensions do not match its pixel data.",
        ));
    }
    Ok(RgbImage::from_fn(width, height, |x, y| {
        let i = (y as usize * width as usize + x as usize) * 4;
        Rgb([rgba[i], rgba[i + 1], rgba[i + 2]])
    }))
}
