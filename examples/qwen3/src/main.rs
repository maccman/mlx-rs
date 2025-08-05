use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::Parser;
use mlx_rs::array;
use mlx_rs::module::{Module, ModuleParametersExt};
use mlx_rs::ops::indexing::{argmax_axis, IndexOp, NewAxis};
use mlx_rs::random::categorical;
use mlx_rs::transforms::eval;
use mlx_rs::Array;
use tokenizers::Tokenizer;

mod model;
use model::{Mistral as QwenModel, MistralInput, MistralOutput, ModelArgs};

#[derive(Parser)]
#[command(about = "Qwen3 (32B 4-bit) inference example using mlx-rs")]
pub struct Cli {
    /// Path to the local directory that contains the model files (config.json, tokenizer.json, *.safetensors)
    #[clap(long, default_value = "../Qwen3-0.6B-MLX-4bit")]
    model_dir: String,

    /// The message to be processed by the model
    #[clap(long, default_value = "Hello, world!")]
    prompt: String,

    /// Maximum number of tokens to generate
    #[clap(long, default_value = "100")]
    max_tokens: usize,

    /// The sampling temperature
    #[clap(long, default_value = "0.7")]
    temp: f32,

    /// The batch size of tokens to generate (evaluation chunk size)
    #[clap(long, default_value = "10")]
    tokens_per_eval: usize,

    /// The PRNG seed
    #[clap(long, default_value = "0")]
    seed: u64,
}

fn get_model_args(model_dir: &Path) -> Result<ModelArgs> {
    let config_path = model_dir.join("config.json");
    let file = File::open(config_path)?;
    #[derive(serde::Deserialize)]
    struct Config {
        hidden_size: i32,
        num_hidden_layers: i32,
        head_dim: i32,
        intermediate_size: i32,
        num_attention_heads: i32,
        num_key_value_heads: i32,
        rms_norm_eps: f32,
        vocab_size: i32,
        rope_theta: Option<f32>,
    }
    let cfg: Config = serde_json::from_reader(file)?;

    Ok(ModelArgs {
        dim: cfg.hidden_size,
        n_layers: cfg.num_hidden_layers,
        head_dim: cfg.head_dim,
        hidden_dim: cfg.intermediate_size,
        n_heads: cfg.num_attention_heads,
        n_kv_heads: cfg.num_key_value_heads,
        norm_eps: cfg.rms_norm_eps,
        vocab_size: cfg.vocab_size,
        rope_theta: cfg.rope_theta,
    })
}

fn load_model(model_dir: &Path) -> Result<QwenModel> {
    let model_args = get_model_args(model_dir)?;
    let mut model = QwenModel::new(&model_args)?;

    // If an index.json is present, stream shards in index order.
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let file = std::fs::File::open(&index_path)?;
        #[derive(serde::Deserialize)]
        struct IndexFile {
            weight_map: std::collections::BTreeMap<String, String>,
        }
        let idx: IndexFile = serde_json::from_reader(file)?;
        let mut unique: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
        for filename in idx.weight_map.values() {
            unique.insert(model_dir.join(filename));
        }
        for shard in unique {
            eprintln!("[INFO] Loading weights from {}", shard.display());
            model.load_safetensors(&shard)?;
        }
    } else {
        // Fallback: load every .safetensors in directory (single-shard or unknown layout)
        let mut shard_paths: Vec<PathBuf> = std::fs::read_dir(model_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .map(|ext| ext == "safetensors")
                    .unwrap_or(false)
            })
            .collect();
        shard_paths.sort();
        for shard in shard_paths {
            eprintln!("[INFO] Loading weights from {}", shard.display());
            model.load_safetensors(&shard)?;
        }
    }

    Ok(model)
}

fn sample(logits: &Array, temp: f32) -> Result<Array> {
    match temp {
        t if t <= 0.0 => Ok(argmax_axis(logits, -1, None)?),
        _ => {
            let logits = logits.multiply(array!(1.0 / temp))?;
            Ok(categorical(logits, None, None, None)?)
        }
    }
}

macro_rules! tri {
    ($expr:expr) => {
        match $expr {
            Ok(val) => val,
            Err(e) => return Some(Err(e.into())),
        }
    };
}

struct Generate<'a> {
    model: &'a mut QwenModel,
    temp: f32,
    state: GenerateState<'a>,
}

enum GenerateState<'a> {
    Start {
        prompt_token: &'a Array,
    },
    Continue {
        y: Array,
        cache: Vec<Option<(Array, Array)>>,
    },
}

impl<'a> Generate<'a> {
    pub fn new(model: &'a mut QwenModel, prompt_token: &'a Array, temp: f32) -> Self {
        Self {
            model,
            temp,
            state: GenerateState::Start { prompt_token },
        }
    }
}

impl Iterator for Generate<'_> {
    type Item = Result<Array>;

    fn next(&mut self) -> Option<Self::Item> {
        match &self.state {
            GenerateState::Start { prompt_token } => {
                let empty_cache = Vec::<Option<(Array, Array)>>::new();
                let input = MistralInput {
                    inputs: prompt_token,
                    cache: &empty_cache,
                };
                let MistralOutput { logits, cache } = tri!(self.model.forward(input));
                let y = tri!(sample(&logits.index((.., -1, ..)), self.temp));

                self.state = GenerateState::Continue {
                    y: y.clone(),
                    cache,
                };
                Some(Ok(y))
            }
            GenerateState::Continue { y, cache } => {
                let next_token = y.index((.., NewAxis));
                let input = MistralInput {
                    inputs: &next_token,
                    cache: cache.as_slice(),
                };
                let MistralOutput {
                    logits,
                    cache: new_cache,
                } = tri!(self.model.forward(input));
                let logits = tri!(logits.squeeze_axes(&[1]));
                let y = tri!(sample(&logits, self.temp));

                self.state = GenerateState::Continue {
                    y: y.clone(),
                    cache: new_cache,
                };
                Some(Ok(y))
            }
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    mlx_rs::random::seed(cli.seed)?;

    let model_dir = PathBuf::from(cli.model_dir);
    eprintln!("[INFO] Loading tokenizer...");
    let tokenizer =
        Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!(e))?;
    eprintln!("[INFO] Building model (this may take a moment)...");
    let mut model = load_model(&model_dir)?;
    // Optionally quantize further if desired; model is already 4-bit
    // model = mlx_rs::nn::quantize(model, None, None)?;

    let encoding = tokenizer
        .encode(cli.prompt.as_str(), true)
        .map_err(|e| anyhow::anyhow!(e))?;
    let prompt_tokens = Array::from(encoding.get_ids()).index(NewAxis);
    print!("{}", cli.prompt);

    let generate = Generate::new(&mut model, &prompt_tokens, cli.temp);
    let mut tokens = Vec::with_capacity(cli.max_tokens);
    for (token_result, ntok) in generate.zip(0..cli.max_tokens) {
        let token = token_result?;
        tokens.push(token);

        if ntok == 0 {
            eval(&tokens)?;
        }

        if tokens.len() % cli.tokens_per_eval == 0 {
            eval(&tokens)?;
            let slice: Vec<u32> = tokens.drain(..).map(|t| t.item::<u32>()).collect();
            let s = tokenizer
                .decode(&slice, true)
                .map_err(|e| anyhow::anyhow!(e))?;
            print!("{}", s);
        }
    }

    // Flush remaining tokens
    eval(&tokens)?;
    let slice: Vec<u32> = tokens.drain(..).map(|t| t.item::<u32>()).collect();
    let s = tokenizer
        .decode(&slice, true)
        .map_err(|e| anyhow::anyhow!(e))?;
    println!("{}", s);

    println!("------");
    Ok(())
}
