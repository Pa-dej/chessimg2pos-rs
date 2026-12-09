//! Prepare training batches in worker threads.
//!
//! Manifest samplers run in Rust. Legacy factories run in a Python child
//! process that sends RGB pixels and metadata over a dedicated pipe.

use std::{
    env,
    error::Error,
    fmt,
    io::{BufReader, Read, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
};

use image::RgbImage;
use serde::Deserialize;

use crate::{
    postprocess::{Corners, Orientation},
    training_data::{
        DataError, ManifestSampler, MixedSampler, Sample, SampleMetadata, Sampler, TrainingExample,
        TrainingStream,
    },
};

type TrainingBatch = Result<Vec<TrainingExample>, DataError>;
type ChildHandle = Arc<Mutex<Child>>;

pub struct BatchStream {
    batch: usize,
    source: BatchSource,
}

enum BatchSource {
    Inline(Box<TrainingStream>),
    Parallel(WorkerPool),
}

impl BatchStream {
    pub fn new(
        specs: &[String],
        seed: i128,
        workers: usize,
        batch: usize,
        corners: bool,
    ) -> Result<Self, DataError> {
        if batch == 0 {
            return Err("training batch size must be positive".into());
        }
        let workers = u32::try_from(workers).map_err(|_| "worker count exceeds u32")?;
        seed.checked_mul(7919)
            .and_then(|value| value.checked_add(i128::from(workers.saturating_sub(1))))
            .ok_or("training seed is outside the supported range")?;
        let specs = specs
            .iter()
            .map(|spec| SamplerSpec::parse(spec))
            .collect::<Result<Vec<_>, _>>()?;
        if specs.is_empty() {
            return Err("at least one training sampler is required".into());
        }
        let source = if workers == 0 {
            let stream = make_stream(&specs, seed, 0, corners, &mut Vec::new())?;
            BatchSource::Inline(Box::new(stream))
        } else {
            let mut pool = WorkerPool::default();
            for worker_id in 0..workers {
                let mut stream = make_stream(&specs, seed, worker_id, corners, &mut pool.children)?;
                let (send, receive) = mpsc::sync_channel(0);
                let stop = Arc::clone(&pool.stop);
                let thread = thread::Builder::new()
                    .name(format!("training-worker-{worker_id}"))
                    .spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            let next = read_batch(&mut stream, batch, Some(&stop));
                            let failed = next.is_err();
                            if send.send(next).is_err() || failed {
                                break;
                            }
                        }
                    })?;
                pool.receivers.push(receive);
                pool.threads.push(thread);
            }
            BatchSource::Parallel(pool)
        };
        Ok(Self { batch, source })
    }

    pub fn next_batch(&mut self) -> TrainingBatch {
        match &mut self.source {
            BatchSource::Inline(stream) => read_batch(stream, self.batch, None),
            BatchSource::Parallel(pool) => {
                let worker = pool.next;
                pool.next = (worker + 1) % pool.receivers.len();
                pool.receivers[worker]
                    .recv()
                    .map_err(|_| format!("training worker {worker} stopped"))?
            }
        }
    }
}

#[derive(Default)]
struct WorkerPool {
    receivers: Vec<Receiver<TrainingBatch>>,
    threads: Vec<JoinHandle<()>>,
    children: Vec<ChildHandle>,
    stop: Arc<AtomicBool>,
    next: usize,
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.receivers.clear();
        for child in &self.children {
            let _ = child.lock().unwrap_or_else(PoisonError::into_inner).kill();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn read_batch(
    stream: &mut TrainingStream,
    size: usize,
    stop: Option<&AtomicBool>,
) -> TrainingBatch {
    let mut batch = Vec::new();
    batch.try_reserve_exact(size)?;
    while batch.len() < size {
        if stop.is_some_and(|stop| stop.load(Ordering::Relaxed)) {
            return Err("training data stream stopped".into());
        }
        match stream.next_example() {
            Ok(example) => batch.push(example),
            Err(error) if error.is::<SamplerProtocolError>() => return Err(error),
            Err(error) => eprintln!("sample error: {error}"),
        }
    }
    Ok(batch)
}

struct SamplerSpec<'a> {
    source: SamplerSource<'a>,
    weight: f64,
}

enum SamplerSource<'a> {
    Manifest(&'a str),
    Factory { module: &'a str, factory: &'a str },
}

impl<'a> SamplerSpec<'a> {
    fn parse(spec: &'a str) -> Result<Self, DataError> {
        let (source, weight) = spec.split_once('@').unwrap_or((spec, ""));
        let weight = if weight.is_empty() {
            1.0
        } else {
            weight.parse()?
        };
        let source = if let Some(path) = source.strip_prefix("manifest:") {
            if path.is_empty() {
                return Err("manifest sampler needs a directory".into());
            }
            SamplerSource::Manifest(path)
        } else {
            let Some((module, factory)) = source.rsplit_once(':') else {
                return Err(format!(
                    "invalid sampler {source:?}; use manifest:DIR or module:factory"
                )
                .into());
            };
            if module.is_empty() || factory.is_empty() {
                return Err(format!("invalid factory sampler {source:?}").into());
            }
            SamplerSource::Factory { module, factory }
        };
        Ok(Self { source, weight })
    }
}

fn make_stream(
    specs: &[SamplerSpec<'_>],
    seed: i128,
    worker_id: u32,
    corners: bool,
    children: &mut Vec<ChildHandle>,
) -> Result<TrainingStream, DataError> {
    let mut sources = Vec::with_capacity(specs.len());
    for spec in specs {
        let sampler: Box<dyn Sampler> = match spec.source {
            SamplerSource::Manifest(path) => Box::new(ManifestSampler::open(
                path,
                seed * 31 + i128::from(worker_id),
            )?),
            SamplerSource::Factory { module, factory } => {
                let sampler = CompatibilitySampler::spawn(module, factory, seed, worker_id)?;
                children.push(Arc::clone(&sampler.child));
                Box::new(sampler)
            }
        };
        sources.push((sampler, spec.weight));
    }
    let sampler = match sources.pop() {
        Some((sampler, _)) if sources.is_empty() => sampler,
        Some(last) => {
            sources.push(last);
            Box::new(MixedSampler::new(
                sources,
                seed * 17 + i128::from(worker_id),
            )?)
        }
        None => return Err("at least one training sampler is required".into()),
    };
    Ok(TrainingStream::new(sampler, seed, worker_id, corners))
}

const MAX_METADATA: usize = 64 * 1024;
const MAX_PIXELS: usize = 256 * 1024 * 1024;

struct CompatibilitySampler {
    name: String,
    child: ChildHandle,
    requests: ChildStdin,
    pipe: BufReader<ChildStdout>,
    ready: bool,
}

impl CompatibilitySampler {
    fn spawn(module: &str, factory: &str, seed: i128, worker_id: u32) -> Result<Self, DataError> {
        let name = format!("{module}:{factory}");
        let python = env::var_os("CHESSIMG2POS_PYTHON")
            .unwrap_or_else(|| if cfg!(windows) { "python" } else { "python3" }.into());
        let mut child = Command::new(&python)
            .args(["-u", "-c", FACTORY_RUNNER, module, factory])
            .arg(seed.to_string())
            .arg(worker_id.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| {
                format!(
                    "cannot start factory {name} with {}: {error}",
                    python.to_string_lossy()
                )
            })?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("cannot open sample pipes for factory {name}").into());
        };
        Ok(Self {
            name,
            child: Arc::new(Mutex::new(child)),
            requests: stdin,
            pipe: BufReader::new(stdout),
            ready: false,
        })
    }

    fn protocol_error(&self, detail: impl fmt::Display) -> DataError {
        SamplerProtocolError(format!("factory {}: {detail}", self.name)).into()
    }
}

impl Drop for CompatibilitySampler {
    fn drop(&mut self) {
        let mut child = self.child.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[derive(Debug)]
struct SamplerProtocolError(String);

impl fmt::Display for SamplerProtocolError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(&self.0)
    }
}

impl Error for SamplerProtocolError {}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Frame {
    Ready,
    Sample {
        width: u32,
        height: u32,
        fen: String,
        white: bool,
        board_box: [f64; 4],
        board_corners: Option<Corners>,
    },
    SampleError {
        message: String,
    },
    FatalError {
        message: String,
    },
}

fn read_header(pipe: &mut impl Read) -> Result<(Frame, usize), DataError> {
    let mut lengths = [0; 8];
    pipe.read_exact(&mut lengths)?;
    let metadata_len = u32::from_be_bytes(lengths[..4].try_into()?) as usize;
    let pixel_len = u32::from_be_bytes(lengths[4..].try_into()?) as usize;
    if metadata_len == 0 || metadata_len > MAX_METADATA || pixel_len > MAX_PIXELS {
        return Err("sample frame exceeds the permitted sizes".into());
    }
    let mut metadata = vec![0; metadata_len];
    pipe.read_exact(&mut metadata)?;
    Ok((serde_json::from_slice(&metadata)?, pixel_len))
}

impl Sampler for CompatibilitySampler {
    fn sample(&mut self) -> Result<Sample, DataError> {
        if !self.ready {
            let (frame, pixel_len) =
                read_header(&mut self.pipe).map_err(|error| self.protocol_error(error))?;
            match frame {
                Frame::Ready if pixel_len == 0 => self.ready = true,
                Frame::FatalError { message } if pixel_len == 0 => {
                    return Err(self.protocol_error(message));
                }
                _ => return Err(self.protocol_error("invalid startup frame")),
            }
        }
        self.requests
            .write_all(&[0])
            .map_err(|error| self.protocol_error(error))?;
        let (frame, pixel_len) =
            read_header(&mut self.pipe).map_err(|error| self.protocol_error(error))?;
        match frame {
            Frame::Sample {
                width,
                height,
                fen,
                white,
                board_box,
                board_corners,
            } => {
                let expected = u64::from(width)
                    .checked_mul(u64::from(height))
                    .and_then(|area| area.checked_mul(3));
                if pixel_len == 0 || expected != Some(pixel_len as u64) {
                    return Err(self.protocol_error("invalid RGB pixel count"));
                }
                let mut pixels = vec![0; pixel_len];
                self.pipe
                    .read_exact(&mut pixels)
                    .map_err(|error| self.protocol_error(error))?;
                let image = RgbImage::from_raw(width, height, pixels)
                    .ok_or_else(|| self.protocol_error("invalid image dimensions"))?;
                Ok(Sample {
                    image,
                    meta: SampleMetadata {
                        fen,
                        orientation: if white {
                            Orientation::White
                        } else {
                            Orientation::Black
                        },
                        board_box,
                        board_corners,
                    },
                })
            }
            _ if pixel_len != 0 => Err(self.protocol_error("unexpected pixels in an error frame")),
            Frame::SampleError { message } => {
                Err(format!("factory {}: {message}", self.name).into())
            }
            Frame::FatalError { message } => Err(self.protocol_error(message)),
            Frame::Ready => Err(self.protocol_error("unexpected startup frame")),
        }
    }
}

const FACTORY_RUNNER: &str = r#"
import os
import sys

# Reserve the pipes for the protocol. Send generator output to stderr.
with os.fdopen(os.dup(0), "rb") as requests, os.fdopen(os.dup(1), "wb") as stream:
    with open(os.devnull, "rb") as empty:
        os.dup2(empty.fileno(), 0)
    os.dup2(2, 1)
    import importlib
    import json
    import struct

    MAX_METADATA = 64 * 1024
    MAX_PIXELS = 256 * 1024 * 1024

    def send(metadata, pixels=b""):
        encoded = json.dumps(metadata, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_METADATA:
            raise ValueError("sample metadata exceeds 64 KiB")
        stream.write(struct.pack("!II", len(encoded), len(pixels)))
        stream.write(encoded)
        stream.write(pixels)
        stream.flush()

    module, factory, seed, worker_id = sys.argv[1:]
    try:
        sampler = getattr(importlib.import_module(module), factory)(int(seed), int(worker_id))
    except Exception as error:
        send({"kind": "fatal_error", "message": repr(error)[:4096]})
        sys.exit(1)

    send({"kind": "ready"})
    while requests.read(1):
        try:
            image, meta = sampler.sample()
            width, height = image.size
            if not (0 < width * height * 3 <= MAX_PIXELS):
                raise ValueError("sample RGB size is outside the permitted range")
            box = [float(x) for x in meta["board_box"]]
            raw_corners = meta.get("board_corners")
            corners = None if raw_corners is None or len(raw_corners) == 0 else [
                [float(x) for x in point] for point in raw_corners
            ]
            if len(box) != 4 or (
                corners is not None
                and (len(corners) != 4 or any(len(point) != 2 for point in corners))
            ):
                raise ValueError("invalid board box or corner dimensions")
            fen = meta["fen"]
            if not isinstance(fen, str):
                raise TypeError("sample FEN must be a string")
            pixels = image.convert("RGB").tobytes()
            send({
                "kind": "sample", "width": width, "height": height,
                "fen": fen, "white": bool(meta["orientation"] == "white"),
                "board_box": box, "board_corners": corners,
            }, pixels)
        except BrokenPipeError:
            break
        except Exception as error:
            send({"kind": "sample_error", "message": repr(error)[:4096]})
"#;
