//! Build ONNX graphs for the inference form of the training models.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use prost::Message;
use tch::{Device, Kind, Tensor, nn};

use crate::training_model::Backbone;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const FLOAT: i32 = 1;
const UINT8: i32 = 2;
const INT8: i32 = 3;
const INT64: i32 = 7;

// Field tags follow the ONNX protobuf schema. Only the fields emitted here are needed.
#[derive(Clone, PartialEq, Message)]
struct Model {
    #[prost(int64, tag = "1")]
    ir_version: i64,
    #[prost(string, tag = "2")]
    producer_name: String,
    #[prost(message, optional, tag = "7")]
    graph: Option<Graph>,
    #[prost(message, repeated, tag = "8")]
    opset_import: Vec<OperatorSet>,
}

#[derive(Clone, PartialEq, Message)]
struct OperatorSet {
    #[prost(int64, tag = "2")]
    version: i64,
}

#[derive(Clone, PartialEq, Message)]
struct Graph {
    #[prost(message, repeated, tag = "1")]
    node: Vec<Node>,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<Initializer>,
    #[prost(message, repeated, tag = "11")]
    input: Vec<ValueInfo>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<ValueInfo>,
}

#[derive(Clone, PartialEq, Message)]
struct Node {
    #[prost(string, repeated, tag = "1")]
    input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(string, tag = "3")]
    name: String,
    #[prost(string, tag = "4")]
    op_type: String,
    #[prost(message, repeated, tag = "5")]
    attribute: Vec<Attribute>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Attribute {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(float, optional, tag = "2")]
    f: Option<f32>,
    #[prost(int64, optional, tag = "3")]
    i: Option<i64>,
    #[prost(int64, repeated, packed = "false", tag = "8")]
    ints: Vec<i64>,
    #[prost(int32, tag = "20")]
    attribute_type: i32,
}

impl Attribute {
    pub fn float(name: &str, value: f32) -> Self {
        Self {
            name: name.into(),
            f: Some(value),
            attribute_type: 1,
            ..Self::default()
        }
    }

    pub fn int(name: &str, value: i64) -> Self {
        Self {
            name: name.into(),
            i: Some(value),
            attribute_type: 2,
            ..Self::default()
        }
    }

    pub fn ints(name: &str, values: &[i64]) -> Self {
        Self {
            name: name.into(),
            ints: values.to_vec(),
            attribute_type: 7,
            ..Self::default()
        }
    }
}

#[derive(Clone, PartialEq, Message)]
struct Initializer {
    #[prost(int64, repeated, packed = "false", tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes, tag = "9")]
    raw_data: Vec<u8>,
}

#[derive(Clone, PartialEq, Message)]
struct ValueInfo {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    value_type: Option<ValueType>,
}

#[derive(Clone, PartialEq, Message)]
struct ValueType {
    #[prost(message, optional, tag = "1")]
    tensor_type: Option<TensorType>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorType {
    #[prost(int32, tag = "1")]
    elem_type: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<TensorShape>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorShape {
    #[prost(message, repeated, tag = "1")]
    dim: Vec<Dimension>,
}

#[derive(Clone, PartialEq, Message)]
struct Dimension {
    #[prost(oneof = "DimensionValue", tags = "1, 2")]
    value: Option<DimensionValue>,
}

#[derive(Clone, PartialEq, prost::Oneof)]
enum DimensionValue {
    #[prost(int64, tag = "1")]
    Fixed(i64),
    #[prost(string, tag = "2")]
    Symbol(String),
}

impl ValueInfo {
    fn float(name: &str, dims: &[i64]) -> Self {
        Self {
            name: name.into(),
            value_type: Some(ValueType {
                tensor_type: Some(TensorType {
                    elem_type: FLOAT,
                    shape: Some(TensorShape {
                        dim: dims
                            .iter()
                            .map(|&dim| Dimension {
                                value: Some(if dim == -1 {
                                    DimensionValue::Symbol("n".into())
                                } else {
                                    DimensionValue::Fixed(dim)
                                }),
                            })
                            .collect(),
                    }),
                }),
            }),
        }
    }
}

pub struct GraphBuilder {
    graph: Graph,
    parameters: HashMap<String, Tensor>,
    added_parameters: HashSet<String>,
    opset: i64,
    next_id: usize,
    quantized: bool,
}

impl GraphBuilder {
    pub fn new(name: &str, store: &nn::VarStore, opset: i64) -> Self {
        Self {
            graph: Graph {
                name: name.into(),
                ..Graph::default()
            },
            parameters: store.variables(),
            added_parameters: HashSet::new(),
            opset,
            next_id: 0,
            quantized: false,
        }
    }

    pub fn enable_quantization(&mut self) {
        self.quantized = true;
    }

    pub fn input(&mut self, name: &str, dims: &[i64]) {
        self.graph.input.push(ValueInfo::float(name, dims));
    }

    pub fn output(&mut self, name: &str, dims: &[i64]) {
        self.graph.output.push(ValueInfo::float(name, dims));
    }

    pub fn named_node(
        &mut self,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: Vec<Attribute>,
    ) {
        self.graph.node.push(Node {
            input: inputs.iter().map(|name| (*name).into()).collect(),
            output: outputs.iter().map(|name| (*name).into()).collect(),
            name: format!("{op}_{}", self.graph.node.len()),
            op_type: op.into(),
            attribute: attrs,
        });
    }

    pub fn node(&mut self, op: &str, inputs: &[&str], attrs: Vec<Attribute>) -> String {
        let output = self.next_name();
        self.named_node(op, inputs, &[&output], attrs);
        output
    }

    pub fn parameter(&mut self, name: &str) -> Result<String> {
        if self.added_parameters.contains(name) {
            return Ok(name.into());
        }
        let tensor = self.tensor(name)?;
        let dims = tensor.size();
        let values = read_f32(tensor)?;
        self.push_floats(name, dims, values);
        self.added_parameters.insert(name.into());
        Ok(name.into())
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.parameters
            .get(name)
            .ok_or_else(|| format!("missing ONNX parameter {name}").into())
    }

    fn push_floats(&mut self, name: &str, dims: Vec<i64>, values: Vec<f32>) {
        self.graph.initializer.push(Initializer {
            dims,
            data_type: FLOAT,
            name: name.into(),
            raw_data: values.into_iter().flat_map(f32::to_le_bytes).collect(),
        });
    }

    pub fn i64s(&mut self, values: &[i64]) -> String {
        self.initializer(
            INT64,
            vec![values.len() as i64],
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )
    }

    pub fn i64_scalar(&mut self, value: i64) -> String {
        self.initializer(INT64, vec![], value.to_le_bytes().to_vec())
    }

    pub fn f32_scalar(&mut self, value: f32) -> String {
        self.initializer(FLOAT, vec![], value.to_le_bytes().to_vec())
    }

    fn initializer(&mut self, data_type: i32, dims: Vec<i64>, raw_data: Vec<u8>) -> String {
        let name = self.next_name();
        self.graph.initializer.push(Initializer {
            dims,
            data_type,
            name: name.clone(),
            raw_data,
        });
        name
    }

    fn next_name(&mut self) -> String {
        let name = format!("__onnx_{}", self.next_id);
        self.next_id += 1;
        name
    }

    pub fn conv(
        &mut self,
        input: &str,
        path: &str,
        stride: i64,
        padding: i64,
        group: i64,
        bias: bool,
    ) -> Result<String> {
        let weight_name = format!("{path}.weight");
        let attrs = vec![
            Attribute::ints("strides", &[stride; 2]),
            Attribute::ints("pads", &[padding; 4]),
            Attribute::int("group", group),
        ];
        let bias = bias
            .then(|| self.parameter(&format!("{path}.bias")))
            .transpose()?;
        if self.quantized {
            let weight = self.tensor(&weight_name)?.shallow_clone();
            let output = self.integer_op("ConvInteger", input, &weight, true, attrs)?;
            return Ok(match bias {
                Some(bias) => {
                    let shape = self.i64s(&[1, -1, 1, 1]);
                    let bias = self.node("Reshape", &[&bias, &shape], vec![]);
                    self.node("Add", &[&output, &bias], vec![])
                }
                None => output,
            });
        }
        let weight = self.parameter(&weight_name)?;
        let mut inputs = vec![input, &weight];
        if let Some(bias) = &bias {
            inputs.push(bias);
        }
        Ok(self.node("Conv", &inputs, attrs))
    }

    pub fn batch_norm(&mut self, input: &str, path: &str) -> Result<String> {
        let weight = self.parameter(&format!("{path}.weight"))?;
        let bias = self.parameter(&format!("{path}.bias"))?;
        let mean = self.parameter(&format!("{path}.running_mean"))?;
        let variance = self.parameter(&format!("{path}.running_var"))?;
        Ok(self.node(
            "BatchNormalization",
            &[input, &weight, &bias, &mean, &variance],
            vec![Attribute::float("epsilon", 1e-5)],
        ))
    }

    pub fn layer_norm(&mut self, input: &str, path: &str, epsilon: f32) -> Result<String> {
        let weight = self.parameter(&format!("{path}.weight"))?;
        let bias = self.parameter(&format!("{path}.bias"))?;
        if self.opset < 17 {
            let mean = self.last_axis_mean(input);
            let centered = self.node("Sub", &[input, &mean], vec![]);
            let squared = self.node("Mul", &[&centered, &centered], vec![]);
            let variance = self.last_axis_mean(&squared);
            let epsilon = self.f32_scalar(epsilon);
            let adjusted = self.node("Add", &[&variance, &epsilon], vec![]);
            let deviation = self.node("Sqrt", &[&adjusted], vec![]);
            let normalized = self.node("Div", &[&centered, &deviation], vec![]);
            let scaled = self.node("Mul", &[&normalized, &weight], vec![]);
            return Ok(self.node("Add", &[&scaled, &bias], vec![]));
        }
        Ok(self.node(
            "LayerNormalization",
            &[input, &weight, &bias],
            vec![
                Attribute::int("axis", -1),
                Attribute::float("epsilon", epsilon),
            ],
        ))
    }

    fn last_axis_mean(&mut self, input: &str) -> String {
        self.node("ReduceMean", &[input], vec![Attribute::ints("axes", &[-1])])
    }

    pub fn linear(&mut self, input: &str, path: &str) -> Result<String> {
        self.linear_named(input, &format!("{path}.weight"), &format!("{path}.bias"))
    }

    pub fn linear_named(&mut self, input: &str, weight: &str, bias: &str) -> Result<String> {
        let bias = self.parameter(bias)?;
        let weight_tensor = self.tensor(weight)?.f_transpose(0, 1)?;
        let product = if self.quantized {
            self.integer_op("MatMulInteger", input, &weight_tensor, false, vec![])?
        } else {
            let transposed = format!("{weight}.transposed");
            if !self.added_parameters.contains(&transposed) {
                self.push_floats(&transposed, weight_tensor.size(), read_f32(&weight_tensor)?);
                self.added_parameters.insert(transposed.clone());
            }
            self.node("MatMul", &[input, &transposed], vec![])
        };
        Ok(self.node("Add", &[&product, &bias], vec![]))
    }

    fn integer_op(
        &mut self,
        op: &str,
        input: &str,
        weight: &Tensor,
        unsigned_weight: bool,
        attrs: Vec<Attribute>,
    ) -> Result<String> {
        let values = read_f32(weight)?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err("cannot quantize nonfinite weights".into());
        }
        let magnitude = values.iter().map(|value| value.abs()).fold(0.0, f32::max);
        let scale = magnitude / 127.0;
        let scale = if scale == 0.0 { 1.0 } else { scale };

        // CPU ConvInteger requires unsigned weights. Shift the zero point with the values.
        let (weight_type, offset) = if unsigned_weight {
            (UINT8, 128)
        } else {
            (INT8, 0)
        };
        let bytes = values
            .into_iter()
            .map(|value| {
                let signed = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i32;
                (signed + offset) as u8
            })
            .collect();
        let weight = self.initializer(weight_type, weight.size(), bytes);
        let weight_zero = self.initializer(weight_type, vec![], vec![offset as u8]);
        let weight_scale = self.f32_scalar(scale);

        let input_quantized = self.next_name();
        let input_scale = self.next_name();
        let input_zero = self.next_name();
        self.named_node(
            "DynamicQuantizeLinear",
            &[input],
            &[&input_quantized, &input_scale, &input_zero],
            vec![],
        );
        let output = self.node(
            op,
            &[&input_quantized, &weight, &input_zero, &weight_zero],
            attrs,
        );
        let output = self.node(
            "Cast",
            &[&output],
            vec![Attribute::int("to", i64::from(FLOAT))],
        );
        let scale = self.node("Mul", &[&input_scale, &weight_scale], vec![]);
        Ok(self.node("Mul", &[&output, &scale], vec![]))
    }

    pub fn transpose(&mut self, input: &str, axes: &[i64]) -> String {
        self.node("Transpose", &[input], vec![Attribute::ints("perm", axes)])
    }

    pub fn gelu(&mut self, input: &str) -> String {
        let sqrt_two = self.f32_scalar(std::f32::consts::SQRT_2);
        let one = self.f32_scalar(1.0);
        let half = self.f32_scalar(0.5);
        let scaled = self.node("Div", &[input, &sqrt_two], vec![]);
        let erf = self.node("Erf", &[&scaled], vec![]);
        let shifted = self.node("Add", &[&erf, &one], vec![]);
        let weighted = self.node("Mul", &[input, &half], vec![]);
        self.node("Mul", &[&weighted, &shifted], vec![])
    }

    pub fn backbone(&mut self, input: &str, path: &str, kind: Backbone) -> Result<String> {
        match kind {
            Backbone::ConvnextTiny => self.convnext(input, path),
            Backbone::Resnet18 => self.resnet(input, path, [2, 2, 2, 2]),
            Backbone::Resnet34 => self.resnet(input, path, [3, 4, 6, 3]),
        }
    }

    fn resnet(&mut self, input: &str, path: &str, blocks: [usize; 4]) -> Result<String> {
        let stem = self.conv(input, &format!("{path}.0"), 2, 3, 1, false)?;
        let stem = self.batch_norm(&stem, &format!("{path}.1"))?;
        let stem = self.node("Relu", &[&stem], vec![]);
        let mut value = self.node(
            "MaxPool",
            &[&stem],
            vec![
                Attribute::ints("kernel_shape", &[3; 2]),
                Attribute::ints("strides", &[2; 2]),
                Attribute::ints("pads", &[1; 4]),
            ],
        );
        for (stage, count) in blocks.into_iter().enumerate() {
            for block in 0..count {
                let path = format!("{path}.{}.{block}", stage + 4);
                let stride = if stage > 0 && block == 0 { 2 } else { 1 };
                let conv1 = self.conv(&value, &format!("{path}.conv1"), stride, 1, 1, false)?;
                let bn1 = self.batch_norm(&conv1, &format!("{path}.bn1"))?;
                let relu = self.node("Relu", &[&bn1], vec![]);
                let conv2 = self.conv(&relu, &format!("{path}.conv2"), 1, 1, 1, false)?;
                let branch = self.batch_norm(&conv2, &format!("{path}.bn2"))?;
                let skip = if stride == 2 {
                    let down =
                        self.conv(&value, &format!("{path}.downsample.0"), stride, 0, 1, false)?;
                    self.batch_norm(&down, &format!("{path}.downsample.1"))?
                } else {
                    value
                };
                let sum = self.node("Add", &[&branch, &skip], vec![]);
                value = self.node("Relu", &[&sum], vec![]);
            }
        }
        Ok(value)
    }

    fn convnext(&mut self, input: &str, path: &str) -> Result<String> {
        let mut value = self.conv(input, &format!("{path}.0.0"), 4, 0, 1, true)?;
        value = self.channel_norm(&value, &format!("{path}.0.1"))?;
        for (stage, (channels, count)) in [(96, 3), (192, 3), (384, 9), (768, 3)]
            .into_iter()
            .enumerate()
        {
            let stage_index = 2 * stage + 1;
            for block in 0..count {
                let path = format!("{path}.{stage_index}.{block}");
                let depthwise =
                    self.conv(&value, &format!("{path}.block.0"), 1, 3, channels, true)?;
                let nhwc = self.transpose(&depthwise, &[0, 2, 3, 1]);
                let norm = self.layer_norm(&nhwc, &format!("{path}.block.2"), 1e-6)?;
                let expanded = self.linear(&norm, &format!("{path}.block.3"))?;
                let activated = self.gelu(&expanded);
                let contracted = self.linear(&activated, &format!("{path}.block.5"))?;
                let nchw = self.transpose(&contracted, &[0, 3, 1, 2]);
                let scale = self.parameter(&format!("{path}.layer_scale"))?;
                let scaled = self.node("Mul", &[&nchw, &scale], vec![]);
                value = self.node("Add", &[&value, &scaled], vec![]);
            }
            if stage < 3 {
                let path = format!("{path}.{}", stage_index + 1);
                let norm = self.channel_norm(&value, &format!("{path}.0"))?;
                value = self.conv(&norm, &format!("{path}.1"), 2, 0, 1, true)?;
            }
        }
        Ok(value)
    }

    fn channel_norm(&mut self, input: &str, path: &str) -> Result<String> {
        let nhwc = self.transpose(input, &[0, 2, 3, 1]);
        let normalized = self.layer_norm(&nhwc, path, 1e-6)?;
        Ok(self.transpose(&normalized, &[0, 3, 1, 2]))
    }

    pub fn write(self, path: &Path) -> Result<()> {
        if self.opset < 13 {
            return Err("ONNX export requires opset 13 or later".into());
        }
        let model = Model {
            ir_version: 8,
            producer_name: "chessimg2pos".into(),
            graph: Some(self.graph),
            opset_import: vec![OperatorSet {
                version: self.opset,
            }],
        };
        std::fs::write(path, model.encode_to_vec())?;
        Ok(())
    }
}

fn read_f32(tensor: &Tensor) -> Result<Vec<f32>> {
    let tensor = tensor
        .f_to_device(Device::Cpu)?
        .f_to_kind(Kind::Float)?
        .f_contiguous()?;
    let mut values = vec![0.0_f32; tensor.numel()];
    let count = values.len();
    tensor.f_copy_data(&mut values, count)?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use ort::session::Session;

    use super::*;

    #[test]
    fn exports_dynamic_shape_and_explicit_zero() -> Result<()> {
        let variables = nn::VarStore::new(Device::Cpu);
        let mut builder = GraphBuilder::new("test", &variables, 17);
        builder.input("image", &[-1, 3]);
        let index = builder.i64_scalar(0);
        builder.named_node(
            "Gather",
            &["image", &index],
            &["result"],
            vec![Attribute::int("axis", 0)],
        );
        builder.named_node(
            "Gather",
            &["image", &index],
            &["second_result"],
            vec![Attribute::int("axis", 0)],
        );
        builder.output("result", &[3]);
        builder.output("second_result", &[3]);

        let directory = tempfile::tempdir()?;
        let path = directory.path().join("model.onnx");
        builder.write(&path)?;
        let model = Model::decode(std::fs::read(path)?.as_slice())?;
        let graph = model.graph.ok_or("missing graph")?;
        let shape = graph.input[0]
            .value_type
            .as_ref()
            .and_then(|value| value.tensor_type.as_ref())
            .and_then(|tensor| tensor.shape.as_ref())
            .ok_or("missing shape")?;
        assert_eq!(shape.dim[0].value, Some(DimensionValue::Symbol("n".into())));
        assert_eq!(graph.node[0].attribute[0].i, Some(0));
        assert!(!graph.node[0].name.is_empty());
        assert!(!graph.node[1].name.is_empty());
        assert_ne!(graph.node[0].name, graph.node[1].name);
        assert_eq!(graph.initializer[0].data_type, INT64);
        assert!(graph.initializer[0].dims.is_empty());
        assert_eq!(graph.output[0].name, "result");
        Ok(())
    }

    #[test]
    #[ignore = "requires ONNX Runtime shared library"]
    fn runs_float_and_quantized_graphs_with_dynamic_batch() -> Result<()> {
        crate::onnx::initialize()?;
        let variables = nn::VarStore::new(Device::Cpu);
        let root = variables.root();
        let conv = &root / "conv";
        let linear = &root / "linear";
        let norm = &root / "norm";
        let _ = conv.var_copy(
            "weight",
            &Tensor::from_slice(&[1_f32, -2.0]).view([2, 1, 1, 1]),
        );
        let _ = conv.var_copy("bias", &Tensor::from_slice(&[0.5_f32, 1.0]));
        let _ = linear.var_copy("weight", &Tensor::from_slice(&[2_f32, -1.0]).view([1, 2]));
        let _ = linear.var_copy("bias", &Tensor::from_slice(&[0.25_f32]));
        let _ = norm.ones("weight", &[2]);
        let _ = norm.zeros("bias", &[2]);
        let directory = tempfile::tempdir()?;
        for opset in [13, 17] {
            for quantized in [false, true] {
                let mut builder = GraphBuilder::new("test", &variables, opset);
                if quantized {
                    builder.enable_quantization();
                }
                builder.input("image", &[-1, 2, 1, 1]);
                let convolved = builder.conv("image", "conv", 1, 0, 2, true)?;
                let shape = builder.i64s(&[0, 2]);
                let features = builder.node("Reshape", &[&convolved, &shape], vec![]);
                let scores = builder.linear(&features, "linear")?;
                let normalized = builder.layer_norm(&features, "norm", 1e-5)?;
                builder.named_node("Identity", &[&scores], &["scores"], vec![]);
                builder.named_node("Identity", &[&normalized], &["norm"], vec![]);
                builder.output("scores", &[-1, 1]);
                builder.output("norm", &[-1, 2]);
                let path = directory.path().join("model.onnx");
                builder.write(&path)?;

                let mut session = Session::builder()?.commit_from_file(path)?;
                let input = ort::value::Tensor::from_array((
                    [2_usize, 2, 1, 1],
                    vec![1_f32, 2.0, -1.0, -2.0],
                ))?;
                let outputs = session.run(ort::inputs! { "image" => input })?;
                let (shape, scores) = outputs["scores"].try_extract_tensor::<f32>()?;
                assert_eq!(&shape[..], &[2, 1]);
                let tolerance = if quantized { 0.1 } else { 1e-6 };
                for (value, expected) in scores.iter().zip([6.25, -5.75]) {
                    assert!(
                        (value - expected).abs() <= tolerance,
                        "{value} != {expected}"
                    );
                }
                let (_, normalized) = outputs["norm"].try_extract_tensor::<f32>()?;
                for (value, expected) in normalized.iter().zip([1.0, -1.0, -1.0, 1.0]) {
                    assert!((value - expected).abs() < 1e-5, "{value} != {expected}");
                }
            }
        }
        Ok(())
    }
}
