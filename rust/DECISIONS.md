# Migration decisions

## ADR-001 Project scope

The port covers the recognition CLI and library, training, ONNX export, benchmark runner, and browser demo. Keep the Python implementation available for comparison. Use temporary PyO3 bindings to compare individual units where the bridge supports their inputs.

## Compatibility choices still open

The FEN port checks exact results against Python. Legacy checkpoint resume, custom sampler plugins, and numerical tolerances for model outputs need separate compatibility decisions. The first replay groups the three tool scripts under auxiliary commands in the test entry point.
