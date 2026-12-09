# Benchmark migration

The Rust benchmark can load suites, call tools, score predictions and write reports. Use `serde_json` for JSON Lines and `Instant` for elapsed time. Keep a predictor session open across suites. The v2 adapter currently calls batch inference in groups of 64. [serde_json](https://docs.rs/serde_json/latest/serde_json/fn.from_str.html) · [Rust Instant](https://doc.rust-lang.org/std/time/struct.Instant.html)

## Tool adapters

| Tool | Rust integration |
| --- | --- |
| `chessimg2pos` | Call the Rust v2 library. Preserve `CHESSIMG2POS_V2_WEIGHTS` and the default weights lookup. |
| `chessimg2pos_v1` | Invoke a small runner in an isolated Python environment pinned to `chessimg2pos==0.1.6`. Preserve `CHESSIMG2POS_MODEL` and per-image error handling. [PyPI release](https://pypi.org/project/chessimg2pos/0.1.6/) |
| `tsoj` | Run the existing bridge in the upstream `uv` environment. Preserve the two rotation flags, the lookup under `BENCH_TOOLS` and the no-sync behavior. [Upstream usage](https://github.com/tsoj/Chess_diagram_to_FEN#usage) · [uv run](https://docs.astral.sh/uv/reference/cli/#uv-run) |
| `fenshot` | Run the TypeScript bridge with Node.js in the upstream workspace so it can resolve `@scoriiu/fenshot`. Preserve the grayscale pipeline, model and orientation code in the bridge. [Upstream package](https://github.com/scoriiu/fenshot#use-it-as-a-library) |

Use explicit program paths and arguments with `std::process::Command`. On Windows, resolve the Node executable and the local tsx entry point directly. [Rust Command](https://doc.rust-lang.org/std/process/struct.Command.html)

Send one absolute image path per JSON line to the child. Read tagged `@@FEN ` lines as a JSON string or null. Check the exit status and require one tagged result per input. Read stdout and stderr as you write to stdin so large suites can exceed pipe capacity. [Rust Stdio](https://doc.rust-lang.org/std/process/struct.Stdio.html#method.piped)

## Comparison cases

- Sort by manifest ID first, then apply `--limit`. A limit of zero keeps all rows. A negative limit drops rows from the end.
- Check a Black-view board where the prediction matches the image orientation. The result should have `exact=true`, `orientation_ok=false` and `squares=64`. A null or invalid prediction scores zero. Test full FEN, expanded placement and hyphen separators.
- Check file names, row order, JSON fields and summary table order. Record elapsed time separately from the scoring fields. Use a fixed clock for report fixtures or normalize only the timing values.
- Use a fixture child process to check spaces and Unicode in paths, log lines before tagged output, missing results and nonzero exits. Replay a small suite with each real comparator after its upstream environment is available.
