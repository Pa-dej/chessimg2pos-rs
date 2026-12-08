use std::sync::OnceLock;

use chessimg2pos::fen;
use image::RgbImage;

const CELL: u32 = 32;
const TILE: u32 = 16;
const BACKGROUNDS: [[u8; 3]; 2] = [[226, 213, 161], [120, 79, 72]];

/// Match the fixed-orientation board rendered by ArcadeGames' chess screen.
pub fn placement(board: &RgbImage) -> Option<String> {
    let matching_cells = (0..64)
        .filter(|&square| {
            let (x, y) = (square % 8, square / 8);
            let background = BACKGROUNDS[((x + y) % 2) as usize];
            [(3, 5), (28, 5), (3, 26), (28, 26)]
                .iter()
                .any(|&(dx, dy)| {
                    distance(board.get_pixel(x * CELL + dx, y * CELL + dy).0, background) <= 42
                })
        })
        .count();
    if matching_cells < 58 {
        return None;
    }

    // Columns follow fen::CLASSES. Each row composites the supplied sprites on one board color.
    static TILES: OnceLock<Option<RgbImage>> = OnceLock::new();
    let tiles = TILES
        .get_or_init(|| {
            image::load_from_memory(include_bytes!("arcade-tiles.png"))
                .ok()
                .map(image::DynamicImage::into_rgb8)
        })
        .as_ref()?;
    let mut pieces = String::with_capacity(71);
    for y in 0..8 {
        if y != 0 {
            pieces.push('/');
        }
        for x in 0..8 {
            pieces.push(match_cell(board, tiles, x, y)?);
        }
    }
    Some(fen::compress(&pieces))
}

fn match_cell(board: &RgbImage, tiles: &RgbImage, x: u32, y: u32) -> Option<char> {
    let samples = 3 * TILE * TILE;
    let background = cell_background(board, x, y);
    let empty_error: u32 = (0..TILE)
        .flat_map(|ty| (0..TILE).map(move |tx| (tx, ty)))
        .map(|(tx, ty)| {
            distance(
                board
                    .get_pixel(x * CELL + 2 * tx + 1, y * CELL + 2 * ty + 1)
                    .0,
                background,
            )
        })
        .sum();
    if empty_error <= 2 * samples {
        return Some('1');
    }
    let mut best = u32::MAX;
    let mut second = u32::MAX;
    let mut piece = '1';
    let offsets = [-2i32, -1, 0, 1, 2];
    for (class, &symbol) in fen::CLASSES.iter().enumerate() {
        // The two atlas rows differ only where the sprite is transparent.
        let template: [[u8; 3]; (TILE * TILE) as usize] = std::array::from_fn(|index| {
            let tx = class as u32 * TILE + index as u32 % TILE;
            let ty = index as u32 / TILE;
            let light = tiles.get_pixel(tx, ty).0;
            if light == tiles.get_pixel(tx, ty + TILE).0 {
                light
            } else {
                background
            }
        });
        let score = offsets
            .into_iter()
            .flat_map(|dy| offsets.map(|dx| (dx, dy)))
            .map(|(dx, dy)| {
                let mut error = 0;
                for ty in 0..TILE {
                    for tx in 0..TILE {
                        let sx = ((x * CELL + 2 * tx + 1) as i32 + dx)
                            .clamp(0, board.width() as i32 - 1)
                            as u32;
                        let sy = ((y * CELL + 2 * ty + 1) as i32 + dy)
                            .clamp(0, board.height() as i32 - 1)
                            as u32;
                        let sample = board.get_pixel(sx, sy).0;
                        error += distance(sample, template[(ty * TILE + tx) as usize]);
                    }
                }
                error
            })
            .min()?;
        if score < best {
            second = best;
            best = score;
            piece = char::from(symbol);
        } else {
            second = second.min(score);
        }
    }
    (best <= 21 * samples && second - best >= samples).then_some(piece)
}

fn cell_background(board: &RgbImage, x: u32, y: u32) -> [u8; 3] {
    let points = [
        (3, 5),
        (28, 5),
        (3, 12),
        (28, 12),
        (3, 20),
        (28, 20),
        (3, 26),
        (28, 26),
    ];
    let colors = points.map(|(dx, dy)| board.get_pixel(x * CELL + dx, y * CELL + dy).0);
    let mut median = [0; 3];
    for (channel, sample) in median.iter_mut().enumerate() {
        let mut values = colors.map(|color| color[channel]);
        values.sort_unstable();
        *sample = values[values.len() / 2];
    }
    median
}

fn distance(left: [u8; 3], right: [u8; 3]) -> u32 {
    left.into_iter()
        .zip(right)
        .map(|(a, b)| u32::from(a.abs_diff(b)))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_king_and_queen_from_sprites_after_moves() -> Result<(), Box<dyn std::error::Error>> {
        let expected = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R";
        let classes = fen::to_indices(expected).map_err(|symbol| symbol.to_string())?;
        let tiles = image::load_from_memory(include_bytes!("arcade-tiles.png"))?.into_rgb8();
        let board = RgbImage::from_fn(256, 256, |x, y| {
            let (file, rank) = (x / CELL, y / CELL);
            let class = classes[(rank * 8 + file) as usize] as u32;
            *tiles.get_pixel(
                class * TILE + x % CELL / 2,
                ((file + rank) % 2) * TILE + y % CELL / 2,
            )
        });
        assert_eq!(placement(&board).as_deref(), Some(expected));
        assert_eq!(placement(&RgbImage::new(256, 256)), None);
        Ok(())
    }
}
