//! Convert model probabilities to a chess position.

use crate::fen;

pub const SQUARES: usize = 64;
pub const PIECE_CLASSES: usize = fen::CLASSES.len();
pub type SquareProbabilities = [[f32; PIECE_CLASSES]; SQUARES];
pub type Corners = [[f64; 2]; 4];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serialization", derive(serde::Serialize))]
#[cfg_attr(feature = "serialization", serde(rename_all = "lowercase"))]
pub enum Orientation {
    White,
    Black,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serialization", derive(serde::Serialize))]
pub struct Prediction {
    pub fen: String,
    pub fen_as_drawn: String,
    pub orientation: Orientation,
    pub orientation_confidence: f32,
    pub confidence: f32,
    pub board_corners: Corners,
    pub legality_changes: usize,
}

/// Apply softmax to one row of logits.
pub fn softmax<const N: usize>(logits: [f32; N]) -> [f32; N] {
    let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let exp = logits.map(|logit| (logit - max).exp());
    let sum: f32 = exp.iter().sum();
    exp.map(|sample| sample / sum)
}

pub fn decode_logits(
    squares: &[f32; SQUARES * PIECE_CLASSES],
    orientation: [f32; 2],
    corners: Corners,
    legality: bool,
) -> Prediction {
    let rows = squares.as_chunks::<PIECE_CLASSES>().0;
    let probabilities = std::array::from_fn(|square| softmax(rows[square]));
    decode(&probabilities, softmax(orientation), corners, legality)
}

/// Read placement and orientation from the board model outputs.
pub fn decode(
    probabilities: &SquareProbabilities,
    orientation: [f32; 2],
    corners: Corners,
    legality: bool,
) -> Prediction {
    let original = probabilities.each_ref().map(best_class);
    let mut classes = original;
    if legality {
        restore_starting_king(&mut classes, orientation[1] > 0.5);
        correct_position(probabilities, &mut classes);
    }

    let chosen_pieces = classes.map(|class| fen::CLASSES[class]);
    let mut placement = String::with_capacity(SQUARES + 7);
    for (square, piece) in chosen_pieces.into_iter().enumerate() {
        if square > 0 && square % 8 == 0 {
            placement.push('/');
        }
        placement.push(char::from(piece));
    }
    let fen_as_drawn = fen::compress(&placement);
    let (fen, board_orientation) = if orientation[1] > 0.5 {
        (fen::flip(&fen_as_drawn), Orientation::Black)
    } else {
        (fen_as_drawn.clone(), Orientation::White)
    };
    let mut selected = probabilities
        .iter()
        .zip(classes)
        .map(|(row, class)| row[class]);
    let confidence = selected.try_fold(f32::INFINITY, |lowest, sample| {
        if sample.is_nan() {
            Err(sample)
        } else {
            Ok(lowest.min(sample))
        }
    });

    Prediction {
        fen,
        fen_as_drawn,
        orientation: board_orientation,
        orientation_confidence: if orientation[1] > orientation[0] {
            orientation[1]
        } else {
            orientation[0]
        },
        confidence: confidence.unwrap_or_else(|nan| nan),
        board_corners: corners,
        legality_changes: classes
            .into_iter()
            .zip(original)
            .filter(|(new, old)| new != old)
            .count(),
    }
}

fn restore_starting_king(classes: &mut [usize; SQUARES], black_view: bool) {
    const INITIAL: &[u8; SQUARES] =
        b"rnbqkbnrpppppppp11111111111111111111111111111111PPPPPPPPRNBQKBNR";
    let index = |square| {
        if black_view {
            SQUARES - 1 - square
        } else {
            square
        }
    };
    // The full starting layout identifies the king even when a piece set makes it look like a queen.
    for (king_square, king, queen) in [(4, 7, 8), (60, 1, 2)] {
        if classes[index(king_square)] == queen
            && INITIAL.iter().enumerate().all(|(square, &piece)| {
                square == king_square || fen::CLASSES[classes[index(square)]] == piece
            })
        {
            classes[index(king_square)] = king;
            return;
        }
    }
}

fn best_class(row: &[f32; PIECE_CLASSES]) -> usize {
    let mut best = 0;
    for class in 1..PIECE_CLASSES {
        if row[class] > row[best] || (row[class].is_nan() && !row[best].is_nan()) {
            best = class;
        }
    }
    best
}

fn correct_position(probabilities: &SquareProbabilities, classes: &mut [usize; SQUARES]) {
    const WHITE_PAWN: usize = 6;
    const BLACK_PAWN: usize = 12;

    for square in (0..8).chain(56..64) {
        if [WHITE_PAWN, BLACK_PAWN].contains(&classes[square]) {
            demote(probabilities, classes, square, &[WHITE_PAWN, BLACK_PAWN]);
        }
    }

    for king in [1, 7] {
        let mut squares: Vec<_> = (0..SQUARES)
            .filter(|&square| classes[square] == king)
            .collect();
        squares.sort_by(|&a, &b| probabilities[b][king].total_cmp(&probabilities[a][king]));
        for &square in squares.iter().skip(1) {
            demote(probabilities, classes, square, &[king]);
        }
    }

    for (side, pawn) in [
        ([1, 2, 3, 4, 5, 6], WHITE_PAWN),
        ([7, 8, 9, 10, 11, 12], BLACK_PAWN),
    ] {
        limit_pieces(probabilities, classes, &[pawn], 8);
        limit_pieces(probabilities, classes, &side, 16);
    }
}

fn limit_pieces(
    probabilities: &SquareProbabilities,
    classes: &mut [usize; SQUARES],
    pieces: &[usize],
    limit: usize,
) {
    let mut squares: Vec<_> = (0..SQUARES)
        .filter(|&square| pieces.contains(&classes[square]))
        .collect();
    squares.sort_by(|&a, &b| probabilities[a][classes[a]].total_cmp(&probabilities[b][classes[b]]));
    for &square in squares.iter().take(squares.len().saturating_sub(limit)) {
        demote(probabilities, classes, square, pieces);
    }
}

fn demote(
    probabilities: &SquareProbabilities,
    classes: &mut [usize; SQUARES],
    square: usize,
    banned: &[usize],
) {
    let row = &probabilities[square];
    if f64::from(row[classes[square]]) >= 0.97 {
        return;
    }
    let mut alternatives = (0..PIECE_CLASSES).filter(|class| !banned.contains(class));
    if let Some(first) = alternatives.next() {
        classes[square] = alternatives.fold(first, |best, class| {
            if row[class] > row[best] || (row[best].is_nan() && !row[class].is_nan()) {
                class
            } else {
                best
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_starting_king_when_read_as_a_queen() -> Result<(), String> {
        let starting = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        for (drawing, initial) in [
            ("rnbqqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", true),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQQBNR", true),
            ("rnbqqbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", false),
            ("rnbqqbnr/kppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", false),
        ] {
            for black_view in [false, true] {
                let drawn = if black_view {
                    fen::flip(drawing)
                } else {
                    drawing.to_owned()
                };
                let mut probabilities = [[0.0; PIECE_CLASSES]; SQUARES];
                let classes = fen::to_indices(&drawn).map_err(|piece| piece.to_string())?;
                for (row, class) in probabilities.iter_mut().zip(classes) {
                    row[class] = 0.99;
                }
                let orientation = if black_view { [0.0, 1.0] } else { [1.0, 0.0] };
                let result = decode(&probabilities, orientation, [[0.0; 2]; 4], true);
                assert_eq!(result.fen, if initial { starting } else { drawing });
                assert_eq!(result.legality_changes, usize::from(initial));
                assert_eq!(
                    decode(&probabilities, orientation, [[0.0; 2]; 4], false).fen,
                    drawing
                );
            }
        }
        Ok(())
    }

    #[test]
    fn corrects_uncertain_squares_and_flips_black_view() {
        let mut probabilities = [[0.0; PIECE_CLASSES]; SQUARES];
        for row in &mut probabilities {
            row[0] = 0.99;
        }
        probabilities[4][7] = 1.0;
        probabilities[60][1] = 1.0;
        probabilities[56] = [0.0; PIECE_CLASSES];
        probabilities[56][6] = 0.55;
        probabilities[56][3] = 0.45;
        probabilities[7] = [0.0; PIECE_CLASSES];
        probabilities[7][1] = 0.6;
        probabilities[7][2] = 0.4;

        let result = decode(&probabilities, [0.1, 0.9], [[0.0; 2]; 4], true);
        assert_eq!(result.fen_as_drawn, "4k2Q/8/8/8/8/8/8/R3K3");
        assert_eq!(result.fen, "3K3R/8/8/8/8/8/8/Q2k4");
        assert_eq!(result.legality_changes, 2);
        assert_eq!(result.orientation, Orientation::Black);
        assert_eq!(result.confidence, 0.4);
    }
}
