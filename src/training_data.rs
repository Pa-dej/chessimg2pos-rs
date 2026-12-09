//! Sample training images and prepare board and locator tensors.

use std::{
    error::Error,
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use image::{ImageReader, Rgb, RgbImage, imageops};
use rand_mt::Mt;
use serde::Deserialize;

use crate::{
    fen,
    postprocess::{Corners, Orientation},
    preprocess::{self, BoardFilter},
};

pub type DataError = Box<dyn Error + Send + Sync>;

pub struct Sample {
    pub image: RgbImage,
    pub meta: SampleMetadata,
}

pub struct SampleMetadata {
    /// Standard FEN placement from White's view.
    pub fen: String,
    pub orientation: Orientation,
    /// Board bounds in pixels, in left, top, right, bottom order.
    pub board_box: [f64; 4],
    /// Board corners in pixels in top-left, top-right, bottom-right, bottom-left order.
    pub board_corners: Option<Corners>,
}

pub trait Sampler: Send {
    fn sample(&mut self) -> Result<Sample, DataError>;
}

#[derive(Deserialize)]
struct ManifestRow {
    image: PathBuf,
    fen: String,
    #[serde(default = "white_orientation")]
    orientation: serde_json::Value,
    board_box: Option<Vec<f64>>,
}

fn white_orientation() -> serde_json::Value {
    serde_json::Value::String("white".into())
}

pub struct ManifestSampler {
    root: PathBuf,
    rows: Vec<ManifestRow>,
    rng: TrainingRng,
}

impl ManifestSampler {
    pub fn open(root: impl AsRef<Path>, seed: i128) -> Result<Self, DataError> {
        let root = root.as_ref();
        let manifest = root.join("manifest.jsonl");
        let mut rows = Vec::new();
        for (index, line) in BufReader::new(File::open(&manifest)?).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            rows.push(
                serde_json::from_str(&line)
                    .map_err(|error| format!("{}:{}: {error}", manifest.display(), index + 1))?,
            );
        }
        if rows.is_empty() {
            return Err(format!("{} contains no samples", manifest.display()).into());
        }
        Ok(Self {
            root: root.into(),
            rows,
            rng: TrainingRng::seeded(seed),
        })
    }
}

impl Sampler for ManifestSampler {
    fn sample(&mut self) -> Result<Sample, DataError> {
        let row = &self.rows[self.rng.index(self.rows.len())];
        let path = self.root.join(&row.image);
        // The training loader reads stored pixels because its boxes use those coordinates.
        let image = (|| ImageReader::open(&path)?.with_guessed_format()?.decode())()
            .map_err(|error| format!("{}: {error}", path.display()))?
            .into_rgb8();
        let board_box = match row.board_box.as_deref() {
            None | Some([]) => [
                0.0,
                0.0,
                f64::from(image.width()),
                f64::from(image.height()),
            ],
            Some(values) => values
                .try_into()
                .map_err(|_| format!("{}: board_box must have four values", path.display()))?,
        };
        let orientation = if row.orientation == "white" {
            Orientation::White
        } else {
            Orientation::Black
        };
        Ok(Sample {
            image,
            meta: SampleMetadata {
                fen: row.fen.clone(),
                orientation,
                board_box,
                // The original manifest sampler only returns a box.
                board_corners: None,
            },
        })
    }
}

pub struct MixedSampler {
    samplers: Vec<Box<dyn Sampler>>,
    cumulative_weights: Vec<f64>,
    total: f64,
    rng: TrainingRng,
}

impl MixedSampler {
    pub fn new(samplers: Vec<(Box<dyn Sampler>, f64)>, seed: i128) -> Result<Self, DataError> {
        let mut total = 0.0;
        let mut cumulative_weights = Vec::with_capacity(samplers.len());
        let mut sources = Vec::with_capacity(samplers.len());
        for (sampler, weight) in samplers {
            if !weight.is_finite() || weight < 0.0 {
                return Err("sampler weights must be finite and nonnegative".into());
            }
            sources.push(sampler);
            total += weight;
            cumulative_weights.push(total);
        }
        if !total.is_finite() || total <= 0.0 {
            return Err("total sampler weight must be finite and positive".into());
        }
        Ok(Self {
            samplers: sources,
            cumulative_weights,
            total,
            rng: TrainingRng::seeded(seed),
        })
    }
}

impl Sampler for MixedSampler {
    fn sample(&mut self) -> Result<Sample, DataError> {
        let value = self.rng.unit() * self.total;
        let last = self.cumulative_weights.len() - 1;
        let index = self.cumulative_weights[..last].partition_point(|weight| *weight <= value);
        self.samplers[index].sample()
    }
}

/// Match CPython's integer seeding, `random()`, and `choice()`.
pub struct TrainingRng(Mt);

impl TrainingRng {
    pub fn seeded(seed: i128) -> Self {
        let magnitude = seed.unsigned_abs();
        let words = [
            magnitude as u32,
            (magnitude >> 32) as u32,
            (magnitude >> 64) as u32,
            (magnitude >> 96) as u32,
        ];
        let count = words
            .iter()
            .rposition(|&word| word != 0)
            .map_or(1, |i| i + 1);
        Self(Mt::new_with_key(words[..count].iter().copied()))
    }

    fn unit(&mut self) -> f64 {
        let high = u64::from(self.0.next_u32() >> 5);
        let low = u64::from(self.0.next_u32() >> 6);
        ((high << 26) | low) as f64 / ((1u64 << 53) as f64)
    }

    fn uniform(&mut self, start: f64, end: f64) -> f64 {
        start + (end - start) * self.unit()
    }

    fn index(&mut self, len: usize) -> usize {
        let limit = len as u64;
        let bits = u64::BITS - limit.leading_zeros();
        loop {
            let value = if bits <= u32::BITS {
                u64::from(self.0.next_u32() >> (u32::BITS - bits))
            } else {
                let low = u64::from(self.0.next_u32());
                let high = u64::from(self.0.next_u32() >> (u64::BITS - bits));
                (high << 32) | low
            };
            if value < limit {
                return value as usize;
            }
        }
    }
}

pub enum LocatorTarget {
    Box([f32; 4]),
    Corners([f32; 8]),
}

impl AsRef<[f32]> for LocatorTarget {
    fn as_ref(&self) -> &[f32] {
        match self {
            Self::Box(values) => values,
            Self::Corners(values) => values,
        }
    }
}

pub struct TrainingExample {
    /// Three normalized channels, each 256 by 256.
    pub board: Vec<f32>,
    /// Class indices in the order shown in the image.
    pub squares: [i64; 64],
    /// Zero for White at the bottom or one for Black.
    pub orientation: i64,
    /// Three normalized channels, each 320 by 320.
    pub locator: Vec<f32>,
    pub target: LocatorTarget,
}

pub fn make_example(
    sample: &Sample,
    rng: &mut TrainingRng,
    train: bool,
    corners_out: bool,
) -> Result<TrainingExample, DataError> {
    let Sample { image, meta } = sample;
    let bounds @ [x0, y0, x1, y1] = meta.board_box;
    let corners = meta
        .board_corners
        .unwrap_or_else(|| preprocess::box_to_corners(bounds));
    if image.is_empty() {
        return Err("training image is empty".into());
    }
    if bounds
        .iter()
        .chain(corners.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err("training board coordinates must be finite".into());
    }
    let width = x1 - x0;
    let height = y1 - y0;
    let mut board = if preprocess::is_axis_aligned(corners) {
        let (crop, filter) = if train {
            let amount = [0.0, 0.01, 0.02, 0.035][rng.index(4)];
            let crop = std::array::from_fn(|i| {
                bounds[i] + rng.uniform(-amount, amount) * [width, height][i % 2]
            });
            let filter = [
                BoardFilter::Bilinear,
                BoardFilter::Bicubic,
                BoardFilter::Lanczos,
                BoardFilter::Box,
            ][rng.index(4)];
            (crop, filter)
        } else {
            (bounds, BoardFilter::Bilinear)
        };
        preprocess::crop_board(image, crop, filter)?
    } else {
        let quad = if train {
            let amount = [0.0, 0.01, 0.02, 0.03][rng.index(4)] * width.max(height);
            corners.map(|point| point.map(|x| x + rng.uniform(-amount, amount)))
        } else {
            corners
        };
        preprocess::warp_board(image, quad)?
    };
    if train && rng.unit() < 0.08 {
        for pixel in board.pixels_mut() {
            let [r, g, b] = pixel.0.map(u32::from);
            let luma = ((19_595 * r + 38_470 * g + 7_471 * b + 0x8000) >> 16) as u8;
            *pixel = Rgb([luma; 3]);
        }
    }
    let placement = match meta.orientation {
        Orientation::White => std::borrow::Cow::Borrowed(meta.fen.as_str()),
        Orientation::Black => std::borrow::Cow::Owned(fen::flip(&meta.fen)),
    };
    let squares = fen::to_indices(&placement)
        .map_err(|piece| format!("invalid FEN piece {piece:?}"))?
        .into_iter()
        .map(|index| index as i64)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "training FEN must describe 64 squares")?;

    let (locator, side, [ox, oy]) = locator_input(image, bounds, rng, train);
    let target = if corners_out {
        LocatorTarget::Corners(std::array::from_fn(|i| {
            let axis = i % 2;
            ((corners[i / 2][axis] - [ox, oy][axis]) / side) as f32
        }))
    } else {
        LocatorTarget::Box(std::array::from_fn(|i| {
            ((bounds[i] - [ox, oy][i % 2]) / side) as f32
        }))
    };
    Ok(TrainingExample {
        board: preprocess::to_array(&board),
        squares,
        orientation: i64::from(meta.orientation == Orientation::Black),
        locator: preprocess::to_array(&locator),
        target,
    })
}

fn locator_input(
    image: &RgbImage,
    [x0, y0, x1, y1]: [f64; 4],
    rng: &mut TrainingRng,
    train: bool,
) -> (RgbImage, f64, [f64; 2]) {
    if train && rng.unit() < 0.3 {
        let width = x1 - x0;
        let height = y1 - y0;
        let margin = rng.uniform(0.0, 0.15);
        let left = (x0 - margin * width * rng.uniform(0.3, 1.7)).max(0.0);
        let top = (y0 - margin * height * rng.uniform(0.3, 1.7)).max(0.0);
        let right = (x1 + margin * width * rng.uniform(0.3, 1.7)).min(f64::from(image.width()));
        let bottom = (y1 + margin * height * rng.uniform(0.3, 1.7)).min(f64::from(image.height()));
        if right - left > 32.0 && bottom - top > 32.0 {
            let (left, top, right, bottom) = (left as u32, top as u32, right as u32, bottom as u32);
            let crop = imageops::crop_imm(image, left, top, right - left, bottom - top).to_image();
            let (locator, side) = preprocess::letterbox(&crop);
            return (locator, f64::from(side), [f64::from(left), f64::from(top)]);
        }
    }
    let (locator, side) = preprocess::letterbox(image);
    (locator, f64::from(side), [0.0, 0.0])
}

pub struct TrainingStream {
    sampler: Box<dyn Sampler>,
    rng: TrainingRng,
    corners_out: bool,
}

impl TrainingStream {
    pub fn new(sampler: Box<dyn Sampler>, seed: i128, worker_id: u32, corners_out: bool) -> Self {
        Self {
            sampler,
            rng: TrainingRng::seeded(seed * 7919 + i128::from(worker_id)),
            corners_out,
        }
    }

    pub fn next_example(&mut self) -> Result<TrainingExample, DataError> {
        make_example(
            &self.sampler.sample()?,
            &mut self.rng,
            true,
            self.corners_out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Sample {
        let image = RgbImage::from_fn(95, 78, |x, y| {
            Rgb(std::array::from_fn(|c| {
                (x * 13 + y * 23 + c as u32 * 67) as u8
            }))
        });
        Sample {
            image,
            meta: SampleMetadata {
                fen: "K7/8/8/8/8/8/8/7k".into(),
                orientation: Orientation::Black,
                board_box: [-1.5, 6.5, 69.5, 57.5],
                board_corners: None,
            },
        }
    }

    fn checksum(data: &[f32]) -> u64 {
        data.iter()
            .flat_map(|value| value.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
    }

    #[test]
    fn integer_seeds_match_python_random() {
        let seed = -281_474_976_710_659;
        let mut rng = TrainingRng::seeded(seed);
        assert_eq!(
            [rng.unit(), rng.unit(), rng.unit()],
            [0.6637937731187679, 0.24509855086171206, 0.5415637030621232],
        );
        let mut rng = TrainingRng::seeded(seed);
        assert_eq!([rng.index(1), rng.index(4), rng.index(5)], [0, 1, 4]);
    }

    #[test]
    fn axis_aligned_examples_match_python_tensors() -> Result<(), DataError> {
        let sample = sample();
        // The seeds cover every resize filter, grayscale, and the locator crop.
        for (seed, board, locator, [ox, oy], side) in [
            (
                7,
                0x216b_22d8_5f57_e13d,
                0x1d8c_b9bb_5dc3_658c,
                [0.0, 2.0],
                71.0,
            ),
            (
                16,
                0xf52c_578a_3d9e_b25d,
                0x7b35_c393_3393_7778,
                [0.0, 3.0],
                74.0,
            ),
            (
                18,
                0xd0ca_8f56_20bf_754f,
                0x0046_5415_ce7b_7e33,
                [0.0, 0.0],
                73.0,
            ),
            (
                20,
                0x373c_d13f_0d9e_171a,
                0xd8bb_5a8d_fc28_3faa,
                [0.0, 0.0],
                95.0,
            ),
        ] {
            let example = make_example(&sample, &mut TrainingRng::seeded(seed), true, false)?;
            assert_eq!(example.board.len(), 3 * 256 * 256);
            assert_eq!(example.locator.len(), 3 * 320 * 320);
            assert_eq!(checksum(&example.board), board, "board at seed {seed}");
            assert_eq!(
                checksum(&example.locator),
                locator,
                "locator at seed {seed}"
            );
            let target = std::array::from_fn::<_, 4, _>(|i| {
                ((sample.meta.board_box[i] - [ox, oy][i % 2]) / side) as f32
            });
            assert_eq!(example.target.as_ref(), target);
            assert_eq!(example.orientation, 1);
            assert_eq!([example.squares[0], example.squares[63]], [7, 1]);
            assert!(example.squares[1..63].iter().all(|index| *index == 0));
        }
        Ok(())
    }

    #[test]
    fn perspective_examples_keep_original_corners_for_targets() -> Result<(), DataError> {
        let mut sample = sample();
        let quad = [[1.0, 6.0], [65.5, 10.5], [69.0, 56.0], [-4.25, 55.0]];
        sample.meta.board_corners = Some(quad);
        for (seed, train, board, locator, oy, side) in [
            (
                42,
                true,
                0xad6c_cb7d_ba34_c65e,
                0x3cde_a965_00f9_4ba3,
                4.0,
                76.0,
            ),
            (
                5,
                true,
                0xe11a_d82d_7eae_15f7,
                0xd8bb_5a8d_fc28_3faa,
                0.0,
                95.0,
            ),
            (
                42,
                false,
                0xacc2_c1e1_a5e5_e8dc,
                0xd8bb_5a8d_fc28_3faa,
                0.0,
                95.0,
            ),
        ] {
            let example = make_example(&sample, &mut TrainingRng::seeded(seed), train, true)?;
            assert_eq!(
                checksum(&example.board),
                board,
                "board at seed {seed} with train={train}"
            );
            assert_eq!(
                checksum(&example.locator),
                locator,
                "locator with train={train}"
            );
            let target = std::array::from_fn::<_, 8, _>(|i| {
                ((quad[i / 2][i % 2] - [0.0, oy][i % 2]) / side) as f32
            });
            assert_eq!(example.target.as_ref(), target);
        }
        Ok(())
    }
}
