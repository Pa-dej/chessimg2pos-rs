use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::onnx::{self, Result};
use crate::postprocess::Prediction;
use sha2::{Digest, Sha256};

const VERSION: &str = "0.2.0";
const URL: &str =
    "https://github.com/mdicio/chessimg2pos/releases/download/v0.2.0/chessimg2pos-v2-onnx.zip";
const SHA256: &str = "920df90f3192cdcb8cd2e167ae1c54124d8cf54263ddf4b894b43534420fdb05";
const MODELS: [&str; 2] = ["board.onnx", "locator.onnx"];

pub enum Predictor {
    Onnx(onnx::Predictor),
    #[cfg(feature = "training")]
    Torch(Box<crate::torch_predictor::TorchPredictor>),
}

impl Predictor {
    pub fn predict_path(&mut self, path: &Path) -> Result<Prediction> {
        match self {
            Self::Onnx(predictor) => predictor.predict_path(path),
            #[cfg(feature = "training")]
            Self::Torch(predictor) => predictor.predict_path(path),
        }
    }

    pub fn predict_batch(&mut self, images: &[image::RgbImage]) -> Result<Vec<Prediction>> {
        match self {
            Self::Onnx(predictor) => predictor.predict_batch(images, None),
            #[cfg(feature = "training")]
            Self::Torch(predictor) => predictor.predict_batch(images, None),
        }
    }
}

pub fn load_predictor(path: Option<PathBuf>, legality: bool) -> Result<Predictor> {
    let path = resolve(path)?;
    if path.is_dir() {
        return Ok(Predictor::Onnx(onnx::Predictor::from_directory(
            &path, legality,
        )?));
    }
    #[cfg(feature = "training")]
    {
        Ok(Predictor::Torch(Box::new(
            crate::torch_predictor::TorchPredictor::from_checkpoint(&path, legality)?,
        )))
    }
    #[cfg(not(feature = "training"))]
    {
        Err("checkpoint files require a build with the training feature".into())
    }
}

pub fn resolve(path: Option<PathBuf>) -> Result<PathBuf> {
    let explicit = path
        .filter(|value| !value.as_os_str().is_empty())
        .or_else(|| {
            std::env::var_os("CHESSIMG2POS_V2_WEIGHTS")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        });
    if let Some(path) = explicit {
        if path.exists() {
            return Ok(path);
        }
        return Err(format!("v2 weights not found: {}", path.display()).into());
    }

    let home =
        std::env::home_dir().ok_or("cannot find the home directory for the weights cache")?;
    let parent = home.join(".cache").join("chessimg2pos").join(VERSION);
    let cache = parent.join("v2");
    if !complete(&cache) {
        fs::create_dir_all(&parent)?;
        download(&parent, &cache)?;
    }
    Ok(cache)
}

fn complete(directory: &Path) -> bool {
    MODELS.iter().all(|model| directory.join(model).is_file())
}

fn download(parent: &Path, cache: &Path) -> Result<()> {
    println!("Downloading model v2 (~170 MB, first use only) from {URL} ...");
    let staging = tempfile::tempdir_in(parent)?;
    let archive_path = staging.path().join("weights.zip");
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(300)))
        .build()
        .new_agent();
    let mut response = agent.get(URL).call()?;
    let mut body = response.body_mut().as_reader();
    let mut file = File::create(&archive_path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0; 128 * 1024];
    loop {
        let size = body.read(&mut buffer)?;
        if size == 0 {
            break;
        }
        let bytes = &buffer[..size];
        file.write_all(bytes)?;
        digest.update(bytes);
    }
    drop(file);
    if format!("{:x}", digest.finalize()) != SHA256 {
        return Err(format!("Downloaded v2 weights do not match the expected SHA-256, so they were not used: {URL}. Try again; if it keeps happening, please open an issue.").into());
    }

    let extracted = staging.path().join("models");
    fs::create_dir(&extracted)?;
    let mut archive = zip::ZipArchive::new(File::open(archive_path)?)?;
    for model in MODELS {
        let mut source = archive.by_name(model)?;
        let mut destination = File::create(extracted.join(model))?;
        io::copy(&mut source, &mut destination)?;
    }

    match fs::rename(&extracted, cache) {
        Ok(()) => Ok(()),
        Err(_) if complete(cache) => Ok(()),
        Err(_) if cache.is_dir() => {
            // Replace each file atomically when repairing a partial cache.
            for model in MODELS {
                fs::rename(extracted.join(model), cache.join(model))?;
            }
            Ok(())
        }
        Err(error) => Err(error.into()),
    }
}
