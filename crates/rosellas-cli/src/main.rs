use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use mlx_rs::Dtype;
use rosellas::{Format, Parakeet, SentenceConfig, TranscribeOptions};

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
    #[arg(long, default_value = "mlx-community/parakeet-tdt-0.6b-v3", env = "ROSELLAS_MODEL")]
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

    /// Verbose output
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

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
        return Ok(());
    }

    // Build transcription options
    let sentence_config = SentenceConfig {
        max_words: cli.max_words,
        silence_gap: cli.silence_gap,
        max_duration: cli.max_duration,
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

        let result = model.transcribe(audio_path, options.clone())?;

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
