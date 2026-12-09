use image::RgbImage;

use super::{box_to_corners, corners_to_box};
use crate::postprocess::Corners;

/// Snap a nearly frontal dark board to its visible checkerboard grid.
pub fn refine_board_grid(image: &RgbImage, corners: Corners) -> Corners {
    let bounds @ [left, top, right, bottom] = corners_to_box(corners);
    let width = right - left;
    let height = bottom - top;
    let side = width.max(height);
    if width.min(height) < 64.0
        || corners.iter().flatten().any(|value| !value.is_finite())
        || !corners
            .into_iter()
            .flatten()
            .zip(box_to_corners(bounds).into_iter().flatten())
            .all(|(value, expected)| (value - expected).abs() <= 0.08 * side)
        || !dark_region(image, bounds)
    {
        return corners;
    }

    let x = fit_axis(&edge_profile(image, true, top, bottom), left, width);
    let y = fit_axis(&edge_profile(image, false, left, right), top, height);
    if let (Some((x, dx)), Some((y, dy))) = (x, y)
        && (dx - dy).abs() <= 0.08 * dx.max(dy)
        && has_dark_checkerboard(image, [x, y], [dx, dy])
    {
        return box_to_corners([x, y, x + 8.0 * dx, y + 8.0 * dy]);
    }
    corners
}

fn dark_region(image: &RgbImage, [left, top, right, bottom]: [f64; 4]) -> bool {
    let mut samples: Vec<_> = (0..8)
        .flat_map(|row| (0..8).map(move |file| (file, row)))
        .filter_map(|(file, row)| {
            let x = left + (f64::from(file) + 0.5) * (right - left) / 8.0;
            let y = top + (f64::from(row) + 0.5) * (bottom - top) / 8.0;
            sample(image, x, y)
        })
        .collect();
    samples.sort_unstable();
    samples.len() >= 32 && samples[samples.len() / 2] <= 110
}

fn luma([r, g, b]: [u8; 3]) -> u32 {
    (77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) / 256
}

fn sample(image: &RgbImage, x: f64, y: f64) -> Option<u32> {
    (x >= 0.0 && y >= 0.0)
        .then(|| image.get_pixel_checked(x as u32, y as u32))
        .flatten()
        .map(|pixel| luma(pixel.0))
}

fn edge_profile(image: &RgbImage, horizontal: bool, low: f64, high: f64) -> Vec<f64> {
    let (length, cross) = if horizontal {
        image.dimensions()
    } else {
        (image.height(), image.width())
    };
    let margin = (high - low) / 16.0;
    let from = (low + margin).clamp(0.0, f64::from(cross)) as u32;
    let to = (high - margin).clamp(0.0, f64::from(cross)) as u32;
    let step = (to.saturating_sub(from) / 96).max(1) as usize;
    let samples: Vec<_> = (from..to).step_by(step).collect();
    let mut edges = vec![0.0; length as usize];
    if samples.is_empty() {
        return edges;
    }
    for boundary in 1..length {
        let value = samples
            .iter()
            .map(|&other| {
                let at = |along| {
                    if horizontal {
                        luma(image.get_pixel(along, other).0)
                    } else {
                        luma(image.get_pixel(other, along).0)
                    }
                };
                at(boundary).abs_diff(at(boundary - 1)).min(48)
            })
            .sum::<u32>();
        edges[boundary as usize] = f64::from(value) / samples.len() as f64;
    }
    edges
}

fn fit_axis(edges: &[f64], start: f64, length: f64) -> Option<(f64, f64)> {
    let pitch = length / 8.0;
    let center = start + length / 2.0;
    let edge = |position: f64| {
        let index = position.round() as isize;
        if index <= 0 || index + 1 >= edges.len() as isize {
            return 0.0;
        }
        let index = index as usize;
        edges[index] + 0.45 * (edges[index - 1] + edges[index + 1])
    };
    let mut best = (0.0, 0.0, 0.0);
    for scale in -18i32..=18 {
        let step = pitch * (1.0 + f64::from(scale) / 100.0);
        for offset in -42i32..=42 {
            let origin = center - 4.0 * step + pitch * f64::from(offset) / 48.0;
            let values = [1, 2, 3, 4, 5, 6, 7].map(|i| edge(origin + f64::from(i) * step));
            let lowest = values.into_iter().fold(f64::INFINITY, f64::min);
            let score = lowest * 0.55 + values.iter().sum::<f64>() * (0.45 / 7.0)
                - 0.012 * f64::from(offset.abs() + scale.abs());
            if lowest >= 3.5 && score > best.0 {
                best = (score, origin, step);
            }
        }
    }
    (best.0 >= 4.5).then_some((best.1, best.2))
}

fn has_dark_checkerboard(image: &RgbImage, origin: [f64; 2], pitch: [f64; 2]) -> bool {
    let mut colors = [Vec::new(), Vec::new()];
    for row in 0..8 {
        for file in 0..8 {
            for (dx, dy) in [(0.15, 0.15), (0.15, 0.85), (0.85, 0.15), (0.85, 0.85)] {
                let x = origin[0] + (f64::from(file) + dx) * pitch[0];
                let y = origin[1] + (f64::from(row) + dy) * pitch[1];
                if let Some(value) = sample(image, x, y) {
                    colors[((row + file) % 2) as usize].push(value);
                }
            }
        }
    }
    if colors.iter().any(|group| group.len() < 88) {
        return false;
    }
    let medians = colors.each_mut().map(|group| {
        group.sort_unstable();
        group[group.len() / 2]
    });
    let contrast = medians[0].abs_diff(medians[1]);
    medians.into_iter().max().unwrap_or_default() <= 110
        && contrast >= 8
        && colors.iter().zip(medians).all(|(group, median)| {
            let close = group
                .iter()
                .filter(|&&value| value.abs_diff(median) <= contrast / 3)
                .count();
            close * 4 >= group.len() * 3
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn aligns_dark_grid_even_when_top_rank_is_partly_outside_the_image() {
        let board = RgbImage::from_fn(291, 276, |x, y| {
            if !(11..275).contains(&x) || y >= 252 {
                return Rgb([20, 32, 39]);
            }
            if ((x - 11) / 33 + (y + 12) / 33) % 2 == 0 {
                Rgb([32, 49, 57])
            } else {
                Rgb([18, 30, 38])
            }
        });
        let guess = [[22.6, 6.9], [283.6, 2.1], [273.2, 265.0], [20.0, 254.1]];
        let actual = corners_to_box(refine_board_grid(&board, guess));
        for (coordinate, expected) in actual.into_iter().zip([11.0, -12.0, 275.0, 252.0]) {
            assert!((coordinate - expected).abs() <= 1.0, "{actual:?}");
        }

        let light = RgbImage::from_fn(291, 276, |x, y| {
            Rgb(board.get_pixel(x, y).0.map(|value| 255 - value))
        });
        assert_eq!(refine_board_grid(&light, guess), guess);
        assert_eq!(refine_board_grid(&RgbImage::new(291, 276), guess), guess);
    }
}
