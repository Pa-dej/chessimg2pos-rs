use serde::{Deserialize, Serialize};
use tch::nn::{self, ModuleT};
use tch::{Tensor, no_grad};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backbone {
    #[default]
    ConvnextTiny,
    #[serde(rename = "resnet18")]
    Resnet18,
    #[serde(rename = "resnet34")]
    Resnet34,
}

impl std::str::FromStr for Backbone {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "convnext_tiny" => Ok(Self::ConvnextTiny),
            "resnet18" => Ok(Self::Resnet18),
            "resnet34" => Ok(Self::Resnet34),
            _ => Err(format!("unknown backbone: {name}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardConfig {
    pub backbone: Backbone,
    pub d: i64,
    pub layers: usize,
    pub heads: i64,
}

impl Default for BoardConfig {
    fn default() -> Self {
        Self {
            backbone: Backbone::ConvnextTiny,
            d: 256,
            layers: 4,
            heads: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocatorConfig {
    pub backbone: Backbone,
    pub outputs: i64,
}

impl Default for LocatorConfig {
    fn default() -> Self {
        Self {
            backbone: Backbone::Resnet18,
            outputs: 4,
        }
    }
}

#[derive(Debug)]
pub struct BoardNet {
    features: nn::SequentialT,
    proj: nn::Conv2D,
    pos: Tensor,
    cls: Tensor,
    encoder: Vec<EncoderLayer>,
    norm: nn::LayerNorm,
    square_head: nn::Linear,
    orient_head: nn::Linear,
}

impl BoardNet {
    pub fn new(path: &nn::Path<'_>, config: BoardConfig) -> Result<Self, String> {
        Self::build(path, path / "features", config)
    }

    pub fn new_with_feature_group(
        path: &nn::Path<'_>,
        config: BoardConfig,
        feature_group: usize,
    ) -> Result<Self, String> {
        Self::build(path, (path / "features").set_group(feature_group), config)
    }

    fn build(
        path: &nn::Path<'_>,
        feature_path: nn::Path<'_>,
        config: BoardConfig,
    ) -> Result<Self, String> {
        let BoardConfig {
            backbone,
            d,
            layers,
            heads,
        } = config;
        if d <= 0 || heads <= 0 || d % heads != 0 || layers == 0 || d > i64::MAX / 4 {
            return Err("invalid board transformer dimensions".into());
        }
        let (features, channels) = backbone_features(&feature_path, backbone);
        let layer_path = path / "encoder" / "layers";
        let first = EncoderLayer::new(&(&layer_path / 0), d, heads);
        let mut encoder = vec![first];
        for index in 1..layers {
            let mut layer = EncoderLayer::new(&(&layer_path / index), d, heads);
            no_grad(|| layer.copy_parameters_from(&encoder[0]));
            encoder.push(layer);
        }
        Ok(Self {
            features,
            proj: nn::conv2d(path / "proj" / 0, channels, d, 1, default_conv(channels, 1)),
            pos: path.var(
                "pos",
                &[1, 65, d],
                nn::Init::Randn {
                    mean: 0.0,
                    stdev: 0.02,
                },
            ),
            cls: path.zeros("cls", &[1, 1, d]),
            encoder,
            norm: nn::layer_norm(path / "norm", vec![d], Default::default()),
            square_head: linear(path / "square_head", d, 13),
            orient_head: linear(path / "orient_head", d, 2),
        })
    }

    pub fn forward_t(&self, image: &Tensor, train: bool) -> (Tensor, Tensor) {
        let mut features = self.features.forward_t(image, train);
        let shape = features.size();
        if shape[2] != 8 || shape[3] != 8 {
            features = features.adaptive_avg_pool2d([8, 8]);
        }
        let patches = features
            .apply(&self.proj)
            .gelu("none")
            .flatten(2, 3)
            .transpose(1, 2);
        let cls = self.cls.expand([patches.size()[0], -1, -1], false);
        let mut tokens = Tensor::cat(&[cls, patches], 1) + &self.pos;
        for layer in &self.encoder {
            tokens = layer.forward_t(&tokens, train);
        }
        let tokens = tokens.apply(&self.norm);
        (
            tokens.narrow(1, 1, 64).apply(&self.square_head),
            tokens.select(1, 0).apply(&self.orient_head),
        )
    }
}

#[derive(Debug)]
pub struct LocatorNet {
    features: nn::SequentialT,
    reduce: nn::Conv2D,
    norm: nn::BatchNorm,
    hidden: nn::Linear,
    output: nn::Linear,
}

impl LocatorNet {
    pub fn new(path: &nn::Path<'_>, config: LocatorConfig) -> Result<Self, String> {
        if !matches!(config.outputs, 4 | 8) {
            return Err("locator model must return 4 or 8 coordinates".into());
        }
        let (features, channels) = backbone_features(&(path / "features"), config.backbone);
        Ok(Self {
            features,
            reduce: nn::conv2d(
                path / "reduce" / 0,
                channels,
                64,
                1,
                default_conv(channels, 1),
            ),
            norm: batch_norm(path / "reduce" / 1, 64),
            hidden: linear(path / "head" / 1, 10 * 10 * 64, 512),
            output: linear(path / "head" / 4, 512, config.outputs),
        })
    }

    pub fn forward_t(&self, image: &Tensor, train: bool) -> Tensor {
        self.features
            .forward_t(image, train)
            .apply(&self.reduce)
            .apply_t(&self.norm, train)
            .relu()
            .flatten(1, -1)
            .apply(&self.hidden)
            .relu()
            .dropout(0.1, train)
            .apply(&self.output)
            .sigmoid()
            * 1.2
            - 0.1
    }
}

#[derive(Debug)]
struct EncoderLayer {
    qkv_weight: Tensor,
    qkv_bias: Tensor,
    attention_output: nn::Linear,
    linear1: nn::Linear,
    linear2: nn::Linear,
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    heads: i64,
}

impl EncoderLayer {
    fn new(path: &nn::Path<'_>, d: i64, heads: i64) -> Self {
        let attention = path / "self_attn";
        let bound = (6.0 / (4.0 * d as f64)).sqrt();
        let output_init = uniform(d);
        Self {
            qkv_weight: attention.var(
                "in_proj_weight",
                &[3 * d, d],
                nn::Init::Uniform {
                    lo: -bound,
                    up: bound,
                },
            ),
            qkv_bias: attention.zeros("in_proj_bias", &[3 * d]),
            attention_output: nn::linear(
                &attention / "out_proj",
                d,
                d,
                nn::LinearConfig {
                    ws_init: output_init,
                    bs_init: Some(nn::Init::Const(0.0)),
                    bias: true,
                },
            ),
            linear1: linear(path / "linear1", d, 4 * d),
            linear2: linear(path / "linear2", 4 * d, d),
            norm1: nn::layer_norm(path / "norm1", vec![d], Default::default()),
            norm2: nn::layer_norm(path / "norm2", vec![d], Default::default()),
            heads,
        }
    }

    fn copy_parameters_from(&mut self, source: &Self) {
        self.qkv_weight.copy_(&source.qkv_weight);
        self.qkv_bias.copy_(&source.qkv_bias);
        for (dst, src) in [
            (&mut self.attention_output, &source.attention_output),
            (&mut self.linear1, &source.linear1),
            (&mut self.linear2, &source.linear2),
        ] {
            dst.ws.copy_(&src.ws);
            copy_optional(&mut dst.bs, &src.bs);
        }
        for (dst, src) in [
            (&mut self.norm1, &source.norm1),
            (&mut self.norm2, &source.norm2),
        ] {
            copy_optional(&mut dst.ws, &src.ws);
            copy_optional(&mut dst.bs, &src.bs);
        }
    }

    fn forward_t(&self, tokens: &Tensor, train: bool) -> Tensor {
        let shape = tokens.size();
        let (batch, sequence, d) = (shape[0], shape[1], shape[2]);
        let head_dim = d / self.heads;
        let qkv = tokens
            .apply(&self.norm1)
            .linear(&self.qkv_weight, Some(&self.qkv_bias))
            .view([batch, sequence, 3, self.heads, head_dim])
            .permute([2, 0, 3, 1, 4]);
        let queries = qkv.select(0, 0);
        let keys = qkv.select(0, 1);
        let values = qkv.select(0, 2);
        let attended = (queries.matmul(&keys.transpose(-2, -1)) / (head_dim as f64).sqrt())
            .softmax(-1, None)
            .dropout(0.1, train)
            .matmul(&values)
            .transpose(1, 2)
            .reshape([batch, sequence, d])
            .apply(&self.attention_output)
            .dropout(0.1, train);
        let residual = tokens + attended;
        let feedforward = residual
            .apply(&self.norm2)
            .apply(&self.linear1)
            .gelu("none")
            .dropout(0.1, train)
            .apply(&self.linear2)
            .dropout(0.1, train);
        residual + feedforward
    }
}

fn copy_optional(target: &mut Option<Tensor>, source: &Option<Tensor>) {
    if let (Some(target), Some(source)) = (target, source) {
        target.copy_(source);
    }
}

fn uniform(fan_in: i64) -> nn::Init {
    let bound = (fan_in as f64).sqrt().recip();
    nn::Init::Uniform {
        lo: -bound,
        up: bound,
    }
}

fn linear(path: nn::Path<'_>, input: i64, output: i64) -> nn::Linear {
    let init = uniform(input);
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: init,
            bs_init: Some(init),
            bias: true,
        },
    )
}

fn default_conv(input: i64, kernel: i64) -> nn::ConvConfig {
    let init = uniform(input * kernel * kernel);
    nn::ConvConfig {
        ws_init: init,
        bs_init: init,
        ..Default::default()
    }
}

fn batch_norm(path: nn::Path<'_>, channels: i64) -> nn::BatchNorm {
    nn::batch_norm2d(
        path,
        channels,
        nn::BatchNormConfig {
            ws_init: nn::Init::Const(1.0),
            ..Default::default()
        },
    )
}

fn backbone_features(path: &nn::Path<'_>, backbone: Backbone) -> (nn::SequentialT, i64) {
    match backbone {
        Backbone::ConvnextTiny => (convnext_tiny(path), 768),
        Backbone::Resnet18 => (resnet(path, [2, 2, 2, 2]), 512),
        Backbone::Resnet34 => (resnet(path, [3, 4, 6, 3]), 512),
    }
}

fn resnet(path: &nn::Path<'_>, blocks: [usize; 4]) -> nn::SequentialT {
    let mut features = nn::seq_t()
        .add(nn::conv2d(path / 0, 3, 64, 7, resnet_conv(64, 7, 2, 3)))
        .add(batch_norm(path / 1, 64))
        .add_fn(Tensor::relu)
        .add_fn(|xs| xs.max_pool2d([3, 3], [2, 2], [1, 1], [1, 1], false));
    let mut input_channels = 64;
    for (stage, (count, output_channels)) in blocks.into_iter().zip([64, 128, 256, 512]).enumerate()
    {
        let stage_path = path / (stage + 4);
        let mut layer = nn::seq_t();
        for index in 0..count {
            let stride = if stage > 0 && index == 0 { 2 } else { 1 };
            layer = layer.add(resnet_block(
                &(&stage_path / index),
                input_channels,
                output_channels,
                stride,
            ));
            input_channels = output_channels;
        }
        features = features.add(layer);
    }
    features
}

fn resnet_conv(output: i64, kernel: i64, stride: i64, padding: i64) -> nn::ConvConfig {
    nn::ConvConfig {
        stride,
        padding,
        bias: false,
        ws_init: nn::Init::Randn {
            mean: 0.0,
            stdev: (2.0 / (output * kernel * kernel) as f64).sqrt(),
        },
        ..Default::default()
    }
}

fn resnet_block(path: &nn::Path<'_>, input: i64, output: i64, stride: i64) -> impl ModuleT + use<> {
    let conv1 = nn::conv2d(
        path / "conv1",
        input,
        output,
        3,
        resnet_conv(output, 3, stride, 1),
    );
    let norm1 = batch_norm(path / "bn1", output);
    let conv2 = nn::conv2d(
        path / "conv2",
        output,
        output,
        3,
        resnet_conv(output, 3, 1, 1),
    );
    let norm2 = batch_norm(path / "bn2", output);
    let downsample = if stride != 1 || input != output {
        Some(
            nn::seq_t()
                .add(nn::conv2d(
                    path / "downsample" / 0,
                    input,
                    output,
                    1,
                    resnet_conv(output, 1, stride, 0),
                ))
                .add(batch_norm(path / "downsample" / 1, output)),
        )
    } else {
        None
    };
    nn::func_t(move |xs, train| {
        let value = xs
            .apply(&conv1)
            .apply_t(&norm1, train)
            .relu()
            .apply(&conv2)
            .apply_t(&norm2, train);
        let skip = match &downsample {
            Some(layer) => layer.forward_t(xs, train),
            None => xs.shallow_clone(),
        };
        (value + skip).relu()
    })
}

fn convnext_tiny(path: &nn::Path<'_>) -> nn::SequentialT {
    let mut features = nn::seq_t().add(
        nn::seq_t()
            .add(nn::conv2d(path / 0 / 0, 3, 96, 4, convnext_conv(4, 0, 1)))
            .add(channel_norm(path / 0 / 1, 96)),
    );
    let mut block = 0;
    for (stage, (channels, count)) in [(96, 3), (192, 3), (384, 9), (768, 3)]
        .into_iter()
        .enumerate()
    {
        let stage_path = path / (2 * stage + 1);
        let mut layer = nn::seq_t();
        for index in 0..count {
            layer = layer.add(convnext_block(
                &(&stage_path / index),
                channels,
                0.1 * block as f64 / 17.0,
            ));
            block += 1;
        }
        features = features.add(layer);
        if stage < 3 {
            let down = path / (2 * stage + 2);
            features = features.add(nn::seq_t().add(channel_norm(&down / 0, channels)).add(
                nn::conv2d(&down / 1, channels, 2 * channels, 2, convnext_conv(2, 0, 1)),
            ));
        }
    }
    features
}

fn convnext_conv(stride: i64, padding: i64, groups: i64) -> nn::ConvConfig {
    nn::ConvConfig {
        stride,
        padding,
        groups,
        ws_init: nn::Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        },
        ..Default::default()
    }
}

fn convnext_norm(path: nn::Path<'_>, channels: i64) -> nn::LayerNorm {
    nn::layer_norm(
        path,
        vec![channels],
        nn::LayerNormConfig {
            eps: 1e-6,
            ..Default::default()
        },
    )
}

fn channel_norm(path: nn::Path<'_>, channels: i64) -> impl ModuleT + use<> {
    let norm = convnext_norm(path, channels);
    nn::func_t(move |xs, _| xs.permute([0, 2, 3, 1]).apply(&norm).permute([0, 3, 1, 2]))
}

fn convnext_block(path: &nn::Path<'_>, channels: i64, drop: f64) -> impl ModuleT + use<> {
    let scale = path.var("layer_scale", &[channels, 1, 1], nn::Init::Const(1e-6));
    let block = path / "block";
    let depthwise = nn::conv2d(
        &block / 0,
        channels,
        channels,
        7,
        convnext_conv(1, 3, channels),
    );
    let norm = convnext_norm(&block / 2, channels);
    let config = nn::LinearConfig {
        ws_init: nn::Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        },
        bs_init: Some(nn::Init::Const(0.0)),
        bias: true,
    };
    let expand = nn::linear(&block / 3, channels, 4 * channels, config);
    let contract = nn::linear(&block / 5, 4 * channels, channels, config);
    nn::func_t(move |xs, train| {
        let branch = xs
            .apply(&depthwise)
            .permute([0, 2, 3, 1])
            .apply(&norm)
            .apply(&expand)
            .gelu("none")
            .apply(&contract)
            .permute([0, 3, 1, 2])
            * &scale;
        if train && drop > 0.0 {
            let survival = 1.0 - drop;
            let mask = Tensor::empty([xs.size()[0], 1, 1, 1], (branch.kind(), branch.device()))
                .bernoulli_float_(survival)
                / survival;
            xs + branch * mask
        } else {
            xs + branch
        }
    })
}
