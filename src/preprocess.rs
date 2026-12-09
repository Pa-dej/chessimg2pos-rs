//! Prepare RGB images for the board and locator models.

mod grid;

pub use grid::refine_board_grid;

use std::{f64::consts::PI, path::Path};

use image::{ImageDecoder, ImageReader, Rgb, RgbImage, imageops};

use crate::postprocess::Corners;

pub const BOARD_SIZE: u32 = 256;
pub const LOCATOR_SIZE: u32 = 320;

/// Resize filters used for board crops.
#[derive(Clone, Copy, Debug)]
pub enum BoardFilter {
    Bilinear,
    Bicubic,
    Lanczos,
    Box,
}

impl BoardFilter {
    fn support(self) -> f64 {
        match self {
            Self::Box => 0.5,
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Box => f64::from(u8::from(x > -0.5 && x <= 0.5)),
            Self::Bilinear => (1.0 - x.abs()).max(0.0),
            Self::Bicubic => {
                let x = x.abs();
                if x < 1.0 {
                    (1.5 * x - 2.5) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
                } else {
                    0.0
                }
            }
            Self::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            Self::Lanczos => 0.0,
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let angle = PI * x;
    angle.sin() / angle
}

/// Read an RGB image and apply its stored orientation.
pub fn load(path: &Path) -> image::ImageResult<RgbImage> {
    let mut decoder = ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image.into_rgb8())
}

/// Normalize RGB channels and write them in channel-first order.
pub fn to_array(image: &RgbImage) -> Vec<f32> {
    let mut values = Vec::with_capacity(image.as_raw().len());
    append_array(image, &mut values);
    values
}

pub(crate) fn append_array(image: &RgbImage, values: &mut Vec<f32>) {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    for channel in 0..3 {
        values.extend(
            image
                .pixels()
                .map(|pixel| (f32::from(pixel[channel]) / 255.0 - MEAN[channel]) / STD[channel]),
        );
    }
}

pub fn box_to_corners([x0, y0, x1, y1]: [f64; 4]) -> Corners {
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

pub fn corners_to_box(corners: Corners) -> [f64; 4] {
    corners.into_iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |[x0, y0, x1, y1], [x, y]| [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
    )
}

pub fn letterbox(image: &RgbImage) -> (RgbImage, u32) {
    let side = image.width().max(image.height());
    if image.width() == image.height() {
        return (resize(image, LOCATOR_SIZE, LOCATOR_SIZE), side);
    }
    let mut square = RgbImage::new(side, side);
    imageops::replace(&mut square, image, 0, 0);
    (resize(&square, LOCATOR_SIZE, LOCATOR_SIZE), side)
}

pub fn refine_crop(image: &RgbImage, corners: Corners) -> (RgbImage, [f64; 2]) {
    let [left, top, width, height] = refine_region(image.width(), image.height(), corners);
    let cropped = imageops::crop_imm(image, left, top, width, height).to_image();
    (cropped, [f64::from(left), f64::from(top)])
}

pub fn refine_region(width: u32, height: u32, corners: Corners) -> [u32; 4] {
    let [x0, y0, x1, y1] = corners_to_box(corners);
    let mx = (x1 - x0) * 0.1;
    let my = (y1 - y0) * 0.1;
    let left = (x0 - mx).trunc().max(0.0);
    let top = (y0 - my).trunc().max(0.0);
    let right = (x1 + mx).trunc().min(f64::from(width));
    let bottom = (y1 + my).trunc().min(f64::from(height));
    if right - left < 32.0 || bottom - top < 32.0 {
        return [0, 0, width, height];
    }
    [
        left as u32,
        top as u32,
        (right - left) as u32,
        (bottom - top) as u32,
    ]
}

pub fn board_input(image: &RgbImage, corners: Corners) -> Result<RgbImage, &'static str> {
    if corners
        .iter()
        .flatten()
        .any(|coordinate| !coordinate.is_finite())
    {
        return Err("board corners must be finite");
    }
    if is_axis_aligned(corners) {
        crop_board(image, corners_to_box(corners), BoardFilter::Bilinear)
    } else {
        warp_board(image, corners)
    }
}

pub fn is_axis_aligned(corners: Corners) -> bool {
    let bounds @ [x0, y0, x1, y1] = corners_to_box(corners);
    let side = (x1 - x0).max(y1 - y0).max(1e-6);
    corners
        .into_iter()
        .flatten()
        .zip(box_to_corners(bounds).into_iter().flatten())
        .all(|(value, expected)| (value - expected).abs() / side <= 0.006)
}

/// Crop the board, fill pixels outside the source with black, and resize.
pub fn crop_board(
    image: &RgbImage,
    bounds: [f64; 4],
    filter: BoardFilter,
) -> Result<RgbImage, &'static str> {
    let [left, top, right, bottom] = bounds.map(f64::round_ties_even);
    let width = checked_extent(right - left)?;
    let height = checked_extent(bottom - top)?;
    let crop = RgbImage::from_fn(width, height, |x, y| {
        let x = left + f64::from(x);
        let y = top + f64::from(y);
        if x >= 0.0 && y >= 0.0 && x < f64::from(image.width()) && y < f64::from(image.height()) {
            *image.get_pixel(x as u32, y as u32)
        } else {
            Rgb([0; 3])
        }
    });
    Ok(resize_with_filter(&crop, BOARD_SIZE, BOARD_SIZE, filter))
}

fn checked_extent(extent: f64) -> Result<u32, &'static str> {
    if !(0.0..=f64::from(u32::MAX)).contains(&extent) {
        return Err("board crop dimensions out of range");
    }
    Ok(extent as u32)
}

pub fn warp_board(image: &RgbImage, mut corners: Corners) -> Result<RgbImage, &'static str> {
    let side = corners
        .iter()
        .zip(corners.iter().cycle().skip(1))
        .map(|([x0, y0], [x1, y1])| (x1 - x0).hypot(y1 - y0))
        .fold(f64::INFINITY, f64::min);
    let scale = side / (1.5 * f64::from(BOARD_SIZE));
    let resized;
    let image = if scale > 1.0 {
        let width = (f64::from(image.width()) / scale)
            .round_ties_even()
            .max(1.0);
        let height = (f64::from(image.height()) / scale)
            .round_ties_even()
            .max(1.0);
        resized = resize(image, width as u32, height as u32);
        corners = corners.map(|point| point.map(|coord| coord / scale));
        &resized
    } else {
        image
    };

    let [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = corners;
    let (dx1, dx2, dx3) = (x1 - x2, x3 - x2, x0 - x1 + x2 - x3);
    let (dy1, dy2, dy3) = (y1 - y2, y3 - y2, y0 - y1 + y2 - y3);
    let determinant = dx1 * dy2 - dx2 * dy1;
    if determinant == 0.0 {
        return Err("singular board quadrilateral");
    }
    let g = (dx3 * dy2 - dx2 * dy3) / determinant;
    let h = (dx1 * dy3 - dx3 * dy1) / determinant;
    let (a, b) = (x1 - x0 + g * x1, x3 - x0 + h * x3);
    let (d, e) = (y1 - y0 + g * y1, y3 - y0 + h * y3);
    Ok(RgbImage::from_fn(BOARD_SIZE, BOARD_SIZE, |x, y| {
        let u = (f64::from(x) + 0.5) / f64::from(BOARD_SIZE);
        let v = (f64::from(y) + 0.5) / f64::from(BOARD_SIZE);
        let divisor = g * u + h * v + 1.0;
        sample(
            image,
            (a * u + b * v + x0) / divisor,
            (d * u + e * v + y0) / divisor,
        )
    }))
}

fn sample(image: &RgbImage, x: f64, y: f64) -> Rgb<u8> {
    if !(0.0..f64::from(image.width())).contains(&x)
        || !(0.0..f64::from(image.height())).contains(&y)
    {
        return Rgb([0; 3]);
    }
    let x = (x - 0.5).clamp(0.0, f64::from(image.width() - 1));
    let y = (y - 0.5).clamp(0.0, f64::from(image.height() - 1));
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = (
        (x0 + 1).min(image.width() - 1),
        (y0 + 1).min(image.height() - 1),
    );
    let (dx, dy) = (x.fract(), y.fract());
    let [tl, tr, bl, br] = [
        image.get_pixel(x0, y0),
        image.get_pixel(x1, y0),
        image.get_pixel(x0, y1),
        image.get_pixel(x1, y1),
    ];
    let lerp = |a: f64, b: f64, fraction| a + (b - a) * fraction;
    Rgb(std::array::from_fn(|channel| {
        let top = lerp(f64::from(tl[channel]), f64::from(tr[channel]), dx);
        let bottom = lerp(f64::from(bl[channel]), f64::from(br[channel]), dx);
        lerp(top, bottom, dy) as u8
    }))
}

// Pillow rounds each pass into RGB8. Keep the same fixed-point weights.
fn resize(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    resize_with_filter(image, width, height, BoardFilter::Bilinear)
}

fn resize_with_filter(image: &RgbImage, width: u32, height: u32, filter: BoardFilter) -> RgbImage {
    if image.is_empty() || width == 0 || height == 0 {
        return RgbImage::new(width, height);
    }
    let resized;
    let horizontal = if width == image.width() {
        image
    } else {
        let weights = resize_weights(image.width(), width, filter);
        let mut output = RgbImage::new(width, image.height());
        for (src, dst) in image
            .as_raw()
            .chunks_exact(image.width() as usize * 3)
            .zip(output.as_mut().chunks_exact_mut(width as usize * 3))
        {
            let (src, _) = src.as_chunks::<3>();
            let (dst, _) = dst.as_chunks_mut::<3>();
            for (pixel, (start, weights)) in dst.iter_mut().zip(&weights) {
                let mut sum = [1 << (WEIGHT_BITS - 1); 3];
                for (channels, &weight) in src[*start as usize..].iter().zip(weights) {
                    for channel in 0..3 {
                        sum[channel] += i32::from(channels[channel]) * weight;
                    }
                }
                *pixel = sum.map(finish_resize_sample);
            }
        }
        if height == image.height() {
            return output;
        }
        resized = output;
        &resized
    };
    if height == image.height() {
        return image.clone();
    }
    let weights = resize_weights(image.height(), height, filter);
    let stride = width as usize * 3;
    let mut output = RgbImage::new(width, height);
    let mut sums = vec![0; stride];
    for (dst, (start, weights)) in output.as_mut().chunks_exact_mut(stride).zip(weights) {
        sums.fill(1 << (WEIGHT_BITS - 1));
        for (src, weight) in horizontal.as_raw()[start as usize * stride..]
            .chunks_exact(stride)
            .zip(weights)
        {
            for (sum, &sample) in sums.iter_mut().zip(src) {
                *sum += i32::from(sample) * weight;
            }
        }
        for (sample, &sum) in dst.iter_mut().zip(&sums) {
            *sample = finish_resize_sample(sum);
        }
    }
    output
}

const WEIGHT_BITS: u32 = 22;

fn resize_weights(input: u32, output: u32, filter: BoardFilter) -> Vec<(u32, Vec<i32>)> {
    let scale = f64::from(input) / f64::from(output);
    let filter_scale = scale.max(1.0);
    let support = filter.support() * filter_scale;
    let inverse_scale = 1.0 / filter_scale;
    (0..output)
        .map(|offset| {
            let center = (f64::from(offset) + 0.5) * scale;
            let start = (center - support + 0.5).max(0.0) as u32;
            let end = (center + support + 0.5).min(f64::from(input)) as u32;
            let weights: Vec<f64> = (start..end)
                .map(|sample| filter.weight((f64::from(sample) - center + 0.5) * inverse_scale))
                .collect();
            let total: f64 = weights.iter().sum();
            let fixed = weights
                .into_iter()
                .map(|weight| {
                    let normalized = if total == 0.0 { weight } else { weight / total };
                    (normalized * f64::from(1u32 << WEIGHT_BITS)).round() as i32
                })
                .collect();
            (start, fixed)
        })
        .collect()
}

fn finish_resize_sample(value: i32) -> u8 {
    (value >> WEIGHT_BITS).clamp(0, 255) as u8
}
