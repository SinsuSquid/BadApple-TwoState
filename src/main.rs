mod gpu;
mod ising;
mod rng;
mod video;

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use crate::gpu::{DEFAULT_GPU_MAX_BATCH, GpuIsingEngine};
use crate::ising::{BoltzmannLut, IsingParams, IsingWorkspace, simulate_frame};
use crate::video::{EncoderConfig, probe_video, read_frame_batch, spawn_decoder, spawn_encoder};

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Backend {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Parser, Debug)]
#[command(
    name = "badapple-twostate",
    about = "Render Bad Apple!! with a coupled 2D Ising Boltzmann lattice averaged over N ensembles per frame"
)]
struct Cli {
    /// Input video file path
    #[arg(short, long, default_value = "BadApple.mp4")]
    input: PathBuf,

    /// Output MP4 video file path
    #[arg(short, long, default_value = "BadApple_Boltzmann1000.mp4")]
    output: PathBuf,

    /// Number of independent Ising Boltzmann ensembles averaged per frame
    #[arg(short = 'N', long, default_value_t = 1000)]
    ensembles: usize,

    /// Temperature T (2D Ising critical temperature T_c ~= 2.269185 at J=1, h=0)
    #[arg(short = 'T', long, default_value_t = 2.35)]
    temperature: f64,

    /// Nearest-neighbor ferromagnetic coupling strength J
    #[arg(short = 'J', long, default_value_t = 1.0)]
    coupling: f64,

    /// External magnetic field amplitude h_0 mapped from pixel intensity [-h_0, +h_0]
    #[arg(short = 'H', long, default_value_t = 1.1)]
    field: f64,

    /// Checkerboard Glauber MCMC sweeps per ensemble per frame
    #[arg(short, long, default_value_t = 16)]
    sweeps: usize,

    /// Optional simulation width (defaults to source video width)
    #[arg(long)]
    width: Option<usize>,

    /// Optional simulation height (defaults to source video height)
    #[arg(long)]
    height: Option<usize>,

    /// Number of frames decoded and processed per parallel batch
    #[arg(long, default_value_t = 48)]
    batch_size: usize,

    /// Optional limit on total frames processed (useful for quick previews)
    #[arg(long)]
    max_frames: Option<usize>,

    /// H.264/AV1 Constant Rate Factor (lower = higher quality)
    #[arg(long, default_value_t = 18)]
    crf: u8,

    /// Target video bitrate for bitrate-controlled encoders like `libopenh264`
    #[arg(long, default_value = "6M")]
    bitrate: String,

    /// Video encoder (`auto`, `libx264`, `libopenh264`, `libsvtav1`, `mpeg4`)
    #[arg(long, default_value = "auto")]
    codec: String,

    /// Base RNG seed for deterministic output
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Compute backend (`auto`, `gpu`, or `cpu`)
    #[arg(long, value_enum, default_value_t = Backend::Auto)]
    backend: Backend,

    /// Render single-ensemble microstate (left) side-by-side with N-ensemble average (right)
    #[arg(long)]
    side_by_side: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    if cli.ensembles == 0 {
        return Err("--ensembles must be at least 1".into());
    }
    if cli.temperature <= 0.0 {
        return Err("--temperature must be positive".into());
    }
    if cli.batch_size == 0 {
        return Err("--batch-size must be at least 1".into());
    }

    let info = probe_video(&cli.input)?;
    let width = cli.width.unwrap_or(info.width);
    let height = cli.height.unwrap_or(info.height);
    if width < 2 || height < 2 {
        return Err("simulation dimensions must be at least 2x2".into());
    }

    let out_width = if cli.side_by_side { width * 2 } else { width };
    let out_height = height;
    if !out_width.is_multiple_of(2) || !out_height.is_multiple_of(2) {
        return Err(format!(
            "output dimensions {out_width}x{out_height} must be even for yuv420p encoding"
        )
        .into());
    }

    let params = IsingParams {
        temperature: cli.temperature,
        coupling: cli.coupling,
        field_strength: cli.field,
        sweeps: cli.sweeps,
        ensembles: cli.ensembles,
        seed: cli.seed,
        side_by_side: cli.side_by_side,
    };

    enum Engine {
        Gpu(Box<GpuIsingEngine>),
        Cpu(BoltzmannLut),
    }

    let gpu_batch_cap = cli.batch_size.min(DEFAULT_GPU_MAX_BATCH);
    let mut engine = match cli.backend {
        Backend::Cpu => Engine::Cpu(BoltzmannLut::from_params(&params)),
        Backend::Gpu | Backend::Auto => {
            match GpuIsingEngine::try_new(width, height, gpu_batch_cap, &params) {
                Ok(gpu) => Engine::Gpu(Box::new(gpu)),
                Err(reason) if cli.backend == Backend::Auto => {
                    eprintln!("GPU unavailable ({reason}), falling back to CPU SIMD backend");
                    Engine::Cpu(BoltzmannLut::from_params(&params))
                }
                Err(reason) => {
                    return Err(format!("GPU backend requested but unavailable: {reason}").into());
                }
            }
        }
    };

    let effective_batch_size = match &engine {
        Engine::Gpu(gpu) => cli.batch_size.min(gpu.max_batch()),
        Engine::Cpu(_) => cli.batch_size,
    };
    let backend_label = match &engine {
        Engine::Gpu(gpu) => format!("GPU: {}", gpu.adapter_name()),
        Engine::Cpu(_) => "CPU: 256-bit SIMD Multi-Spin + Rayon".to_string(),
    };

    eprintln!(
        "BadApple Two-State Boltzmann | {} | {}x{} -> {}x{} @ {} fps | N={} ensembles | T={:.3} J={:.3} h0={:.3} sweeps={}",
        backend_label,
        info.width,
        info.height,
        out_width,
        out_height,
        info.fps,
        params.ensembles,
        params.temperature,
        params.coupling,
        params.field_strength,
        params.sweeps,
    );

    let total_expected = match (info.nb_frames, cli.max_frames) {
        (Some(n), Some(m)) => Some(n.min(m as u64)),
        (Some(n), None) => Some(n),
        (None, Some(m)) => Some(m as u64),
        (None, None) => None,
    };

    let pb = match total_expected {
        Some(total) => {
            let pb = ProgressBar::new(total);
            pb.set_style(
                ProgressStyle::with_template(
                    "[{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} frames ({per_sec}, ETA {eta})",
                )?
                .progress_chars("##-"),
            );
            pb
        }
        None => {
            let pb = ProgressBar::new_spinner();
            pb.set_style(ProgressStyle::with_template(
                "[{elapsed_precise}] {pos} frames ({per_sec})",
            )?);
            pb
        }
    };

    let (mut decoder, mut dec_stdout) =
        spawn_decoder(&cli.input, width, height, info.width, info.height)?;
    let (mut encoder, mut enc_stdin) = spawn_encoder(&EncoderConfig {
        output: &cli.output,
        audio_source: &cli.input,
        has_audio: info.has_audio,
        out_width,
        out_height,
        fps: &info.fps,
        crf: cli.crf,
        bitrate: &cli.bitrate,
        codec: &cli.codec,
    })?;

    let in_frame_bytes = width * height;
    let out_frame_bytes = out_width * out_height;
    let mut in_buf = Vec::with_capacity(in_frame_bytes * effective_batch_size);
    let mut out_buf = Vec::with_capacity(out_frame_bytes * effective_batch_size);

    let t0 = Instant::now();
    let mut frame_offset = 0usize;
    let mut stopped_early = false;

    loop {
        let remaining_cap = match cli.max_frames {
            Some(max_f) => {
                if frame_offset >= max_f {
                    stopped_early = true;
                    break;
                }
                effective_batch_size.min(max_f - frame_offset)
            }
            None => effective_batch_size,
        };

        let frames_read =
            read_frame_batch(&mut dec_stdout, in_frame_bytes, remaining_cap, &mut in_buf)?;
        if frames_read == 0 {
            break;
        }

        out_buf.resize(frames_read * out_frame_bytes, 0);

        match &mut engine {
            Engine::Gpu(gpu) => {
                gpu.simulate_batch(frame_offset, &in_buf, &mut out_buf)?;
            }
            Engine::Cpu(lut) => {
                in_buf
                    .par_chunks_exact(in_frame_bytes)
                    .zip(out_buf.par_chunks_exact_mut(out_frame_bytes))
                    .enumerate()
                    .for_each_init(
                        || IsingWorkspace::new(width, height),
                        |ws, (local_idx, (in_frame, out_frame))| {
                            simulate_frame(
                                frame_offset + local_idx,
                                in_frame,
                                &params,
                                lut,
                                ws,
                                out_frame,
                            );
                        },
                    );
            }
        }

        enc_stdin.write_all(&out_buf)?;
        frame_offset += frames_read;
        pb.inc(frames_read as u64);
    }

    pb.finish_with_message("encoding finalized");

    drop(enc_stdin);

    if stopped_early {
        let _ = decoder.kill();
        drop(dec_stdout);
        let _ = decoder.wait();
    } else {
        drop(dec_stdout);
        let dec_status = decoder.wait()?;
        if !dec_status.success() {
            return Err(format!("ffmpeg decoder exited with {dec_status}").into());
        }
    }

    let enc_status = encoder.wait()?;
    if !enc_status.success() {
        return Err(format!("ffmpeg encoder exited with {enc_status}").into());
    }

    let elapsed = t0.elapsed();
    let total_updates =
        (frame_offset as f64) * (in_frame_bytes as f64) * (params.ensembles as f64) * (params.sweeps as f64);
    let gupdates_per_sec = total_updates / elapsed.as_secs_f64() / 1e9;
    eprintln!(
        "Done! Rendered {frame_offset} frames to {} in {:.2}s ({:.2} fps, {:.2} G spin-updates/s)",
        cli.output.display(),
        elapsed.as_secs_f64(),
        frame_offset as f64 / elapsed.as_secs_f64(),
        gupdates_per_sec,
    );

    Ok(())
}
