# ONNX inference, export, and quantization

## Inference

`ort` wraps the same ONNX Runtime engine as the Python package. Use it to run the released models on CPU and check exported models. Match input and output names, float32 NCHW tensors, and batch behavior. Pin the runtime for the comparison so you can isolate preprocessing differences. [ort repository](https://github.com/pykeio/ort), [ONNX Runtime inference API](https://onnxruntime.ai/docs/api/python/api_summary.html)

## Export

The current exporter uses `torch.onnx.export` with `dynamo=False`, the legacy Python export path. For a standalone Rust implementation, emit a `ModelProto` for the supported BoardNet and LocatorNet architectures. Use the ONNX protobuf schema to serialize initializers and operators. [PyTorch export API](https://docs.pytorch.org/docs/stable/onnx_export.html), [ONNX protobuf schema](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto3)

Preserve the default opset of 17 and honor the requested opset where its operators allow the graph. At opset 17, express attention with its constituent operations. Keep the dynamic batch axis and the existing model interfaces. BoardNet takes `board` and returns `squares` and `orientation`. LocatorNet takes `image` and returns `box`. [ONNX operator reference](https://onnx.ai/onnx/operators/)

Validate both locator output widths, batches of size one and two, and every supported backbone. Compare logits and square argmax with the checkpoint on real images, as the Python export check does.

## Dynamic INT8 quantization

The Python flag `--quantize` uses ONNX Runtime's offline graph rewrite with signed INT8 weights and UINT8 dynamic activations. A native port needs the integer operator rewrites for these two exported graphs. The Python quantizer uses its integer operator registry by default and limits dynamic MatMul quantization to constant right operands. [ONNX Runtime quantization source](https://raw.githubusercontent.com/microsoft/onnxruntime/main/onnxruntime/python/tools/quantization/quantize.py)

Check which operators the installed Python quantizer rewrites. Test zero-range activations, values halfway between quantization levels, and output names. Run every emitted quantized operator on the target runtime. Compare quantized outputs with the Python quantized files independently of the float32 export check. [DynamicQuantizeLinear specification](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)
