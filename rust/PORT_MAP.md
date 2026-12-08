# Port map: chessimg2pos-rs

1 of 5 units have a Rust port; no original changed since it was recorded.

## Ports

| Unit | Crate | In Rust | Kept in the original | Cases | Last diff | Original | Last change |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `python/src/chessimg2pos/v2/fen.py` | `rust/fen-rs` | `expand`, `compress`, `flip`, `to_indices`, `from_indices` | - | 69 | 69/69 | unchanged | none |

## Not ported yet

In the order `analyze` suggests.

| Unit | Status | Lines | Exports | Readiness |
| --- | --- | ---: | ---: | ---: |
| `python/src/chessimg2pos/` | ready | 85 | 2 | 100 |
| `python/tools/benchmark/` | ready | 130 | 9 | 83 |
| `python/tools/` | blocked | 231 | 5 | 63 |
| `python/tools/benchmark/adapters/` | caution | 138 | 4 | 78 |

1 of these units has no port on purpose (1 blocked, 0 kept in the original), so 3 units are left to port:

- `python/tools/`: blocked, Uses dynamic code (eval, code built at runtime or computed imports)

Regenerate with `rust-anything map --write`. Commit this file: when the original changes upstream, the next map marks every port whose recording it outdated.
