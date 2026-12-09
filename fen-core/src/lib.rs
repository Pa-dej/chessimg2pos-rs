//! Convert chess piece placements between FEN and model classes.

#![forbid(unsafe_code)]

pub const CLASSES: &[u8; 13] = b"1KQRBNPkqrbnp";

/// Replace FEN digits 2 through 8 with empty squares.
pub fn expand(placement: &str) -> String {
    let mut expanded = String::with_capacity(placement.len());
    for symbol in placement.chars() {
        match symbol {
            '2'..='8' => expanded.extend(std::iter::repeat_n('1', symbol as usize - '0' as usize)),
            _ => expanded.push(symbol),
        }
    }
    expanded
}

/// Compress runs of empty squares, up to eight squares at a time.
pub fn compress(placement: &str) -> String {
    let mut compressed = String::with_capacity(placement.len());
    let mut symbols = placement.chars().peekable();
    while let Some(symbol) = symbols.next() {
        if symbol != '1' {
            compressed.push(symbol);
            continue;
        }
        let mut count = 1;
        while count < 8 && symbols.next_if_eq(&'1').is_some() {
            count += 1;
        }
        compressed.push(char::from(b'0' + count));
    }
    compressed
}

/// Rotate a placement by 180 degrees.
pub fn flip(placement: &str) -> String {
    compress(&expand(placement).chars().rev().collect::<String>())
}

/// Read model classes in row order, starting at the top left.
pub fn to_indices(placement: &str) -> Result<Vec<usize>, char> {
    expand(placement)
        .chars()
        .filter(|&symbol| symbol != '/')
        .map(|symbol| {
            CLASSES
                .iter()
                .position(|&piece| char::from(piece) == symbol)
                .ok_or(symbol)
        })
        .collect()
}

/// Format up to 64 model classes as eight ranks.
pub fn from_indices(indices: impl IntoIterator<Item = i64>) -> Result<String, i64> {
    let mut pieces = String::with_capacity(64);
    for index in indices {
        // Python accepts negative indices into the class table.
        let offset = if index < 0 { index + 13 } else { index };
        let piece = usize::try_from(offset)
            .ok()
            .and_then(|offset| CLASSES.get(offset))
            .ok_or(index)?;
        if pieces.len() < 64 {
            pieces.push(char::from(*piece));
        }
    }
    let mut ranks = pieces.as_bytes().chunks(8);
    let placement = (0..8)
        .map(|_| {
            ranks
                .next()
                .unwrap_or_default()
                .iter()
                .copied()
                .map(char::from)
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/");
    Ok(compress(&placement))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_board_classes() -> Result<(), String> {
        let placement = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        assert_eq!(flip(&flip(placement)), placement);
        let indices = to_indices(placement).map_err(|symbol| symbol.to_string())?;
        assert_eq!(indices.len(), 64);
        assert_eq!(
            from_indices(indices.into_iter().map(|index| index as i64)),
            Ok(placement.to_owned())
        );
        Ok(())
    }

    #[test]
    fn preserves_non_board_inputs() {
        assert_eq!(compress("1111111111"), "82");
        assert_eq!(flip("♟1/2♔"), "♔2/1♟");
        assert_eq!(from_indices([-1, -13, 1]), Ok("p1K///////".to_owned()));
        assert_eq!(from_indices([13]), Err(13));
    }
}
