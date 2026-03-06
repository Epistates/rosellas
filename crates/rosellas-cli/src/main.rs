use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use mlx_rs::Dtype;
use rosellas::{
    Format, Parakeet, PipelineMetrics, RuntimeConfig, SentenceConfig, TranscribeOptions,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Precision {
    Bf16,
    Fp32,
}

impl From<Precision> for Dtype {
    fn from(p: Precision) -> Self {
        match p {
            Precision::Bf16 => Dtype::Bfloat16,
            Precision::Fp32 => Dtype::Float32,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    Txt,
    Srt,
    Vtt,
    Json,
    All,
}

impl OutputFormat {
    fn formats(&self) -> Vec<Format> {
        match self {
            Self::Txt => vec![Format::Txt],
            Self::Srt => vec![Format::Srt],
            Self::Vtt => vec![Format::Vtt],
            Self::Json => vec![Format::Json],
            Self::All => vec![Format::Txt, Format::Srt, Format::Vtt, Format::Json],
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "rosellas",
    about = "High-performance ASR for Apple Silicon",
    version,
    author
)]
struct Cli {
    /// Audio files to transcribe
    #[arg(required = true)]
    audio_files: Vec<PathBuf>,

    /// HuggingFace model ID or local path
    #[arg(
        long,
        default_value = "mlx-community/parakeet-tdt-0.6b-v3",
        env = "ROSELLAS_MODEL"
    )]
    model: String,

    /// Output directory
    #[arg(long, short = 'o')]
    output_dir: Option<PathBuf>,

    /// Output format
    #[arg(long, default_value = "srt", value_enum, env = "ROSELLAS_FORMAT")]
    format: OutputFormat,

    /// Model precision
    #[arg(long, default_value = "bf16", value_enum)]
    precision: Precision,

    /// HuggingFace cache directory
    #[arg(long, env = "ROSELLAS_CACHE_DIR")]
    cache_dir: Option<PathBuf>,

    /// Runtime configuration file (JSON)
    #[arg(long, env = "ROSELLAS_CONFIG")]
    config: Option<PathBuf>,

    /// Chunk duration for long audio (seconds, 0 to disable)
    #[arg(long, default_value = "120")]
    chunk_duration: f32,

    /// Overlap between chunks (seconds)
    #[arg(long, default_value = "15")]
    overlap: f32,

    /// Maximum words per sentence
    #[arg(long)]
    max_words: Option<usize>,

    /// Split on silence gaps longer than this (seconds)
    #[arg(long)]
    silence_gap: Option<f32>,

    /// Maximum sentence duration (seconds)
    #[arg(long)]
    max_duration: Option<f32>,

    /// Print model info and exit
    #[arg(long)]
    info: bool,

    /// Verbose output (includes timing metrics)
    #[arg(short, long)]
    verbose: bool,

    /// Print only timing metrics (no transcription output)
    #[arg(long)]
    timings_only: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Load runtime config (file + CLI overrides)
    let runtime_config = load_runtime_config(&cli);

    // Build model
    if cli.verbose {
        eprintln!("Loading model: {}", cli.model);
    }

    let mut builder = Parakeet::from_pretrained(&cli.model)?;

    if let Some(cache_dir) = cli.cache_dir {
        builder = builder.cache_dir(cache_dir);
    }

    builder = match cli.precision {
        Precision::Bf16 => builder.bf16(),
        Precision::Fp32 => builder.fp32(),
    };

    let mut model = builder.build()?;

    // Print info and exit if requested
    if cli.info {
        println!("Model: {}", cli.model);
        println!("Kind: {}", model.kind());
        println!("Vocabulary size: {}", model.vocabulary().len());
        println!("Encoder layers: {}", model.config().encoder.n_layers);
        println!("Model dimension: {}", model.config().encoder.d_model);
        println!("Frame duration: {:.4}s", model.frame_duration());
        return Ok(());
    }

    // Build transcription options
    let sentence_config = SentenceConfig {
        max_words: cli.max_words.or(runtime_config.sentence.max_words),
        silence_gap: cli.silence_gap.or(runtime_config.sentence.silence_gap),
        max_duration: cli.max_duration.or(runtime_config.sentence.max_duration),
    };

    let options = TranscribeOptions::new()
        .with_sentences(sentence_config)
        .with_chunking(cli.chunk_duration, cli.overlap);

    // Determine output directory
    let output_dir = cli.output_dir.unwrap_or_else(|| PathBuf::from("."));

    // Process each file
    for audio_path in &cli.audio_files {
        if cli.verbose {
            eprintln!("Transcribing: {}", audio_path.display());
        }

        // Use transcribe_with_metrics for verbose/timing output
        let (result, metrics) = model.transcribe_with_metrics(audio_path, options.clone())?;

        // Print metrics if verbose or timings_only
        if cli.verbose || cli.timings_only {
            print_metrics(&metrics, audio_path);
        }

        // Skip output if timings_only
        if cli.timings_only {
            continue;
        }

        // Get base output filename
        let stem = audio_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");

        // Write output files
        for format in cli.format.formats() {
            let output_path = output_dir.join(format!("{}.{}", stem, format.extension()));
            result.write(&output_path, format)?;

            if cli.verbose {
                eprintln!("Wrote: {}", output_path.display());
            }
        }

        // Print text to stdout if not verbose
        if !cli.verbose {
            println!("{}", result.text());
        }
    }

    Ok(())
}

/// Load runtime configuration from file with CLI overrides.
fn load_runtime_config(cli: &Cli) -> RuntimeConfig {
    let base_config = if let Some(ref config_path) = cli.config {
        RuntimeConfig::load_or_default(config_path)
    } else {
        RuntimeConfig::default()
    };

    // Apply CLI overrides
    let precision_str = match cli.precision {
        Precision::Bf16 => "bf16",
        Precision::Fp32 => "fp32",
    };

    base_config.merge_cli(
        Some(precision_str),
        Some(cli.verbose),
        Some(cli.chunk_duration),
        Some(cli.overlap),
        cli.max_words,
        cli.silence_gap,
        cli.max_duration,
    )
}

/// Print pipeline metrics in a readable format.
fn print_metrics(metrics: &PipelineMetrics, audio_path: &PathBuf) {
    eprintln!("--- Pipeline Metrics: {} ---", audio_path.display());

    if let Some(d) = metrics.prepare_duration {
        eprintln!(
            "  Prepare (audio → mel):  {:>8.1}ms",
            d.as_secs_f64() * 1000.0
        );
    }
    if let Some(d) = metrics.encode_duration {
        eprintln!(
            "  Encode  (mel → hidden): {:>8.1}ms",
            d.as_secs_f64() * 1000.0
        );
    }
    if let Some(d) = metrics.decode_duration {
        eprintln!(
            "  Decode  (hidden → tok): {:>8.1}ms",
            d.as_secs_f64() * 1000.0
        );
    }
    if let Some(d) = metrics.output_duration {
        eprintln!(
            "  Output  (tok → text):   {:>8.1}ms",
            d.as_secs_f64() * 1000.0
        );
    }
    if let Some(d) = metrics.total_duration {
        eprintln!(
            "  Total:                  {:>8.1}ms",
            d.as_secs_f64() * 1000.0
        );
    }

    if let Some(frames) = metrics.num_frames {
        eprintln!("  Frames processed: {}", frames);
    }
    if let Some(tokens) = metrics.num_tokens {
        eprintln!("  Tokens decoded: {}", tokens);
    }
    if let Some(tps) = metrics.tokens_per_second() {
        eprintln!("  Throughput: {:.1} tok/s", tps);
    }

    eprintln!("---");
}
