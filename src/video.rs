use std::io::{self, Read};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const DEFAULT_FPS: &str = "30/1";

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
    pub fps: String,
    pub nb_frames: Option<u64>,
    pub has_audio: bool,
}

/// Probes input video dimensions, frame rate, frame count, and audio presence via `ffprobe`.
pub fn probe_video(path: &Path) -> io::Result<VideoInfo> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,nb_frames",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()?;

    if !output.status.success() {
        return Err(io::Error::other(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let mut in_video = false;
    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut fps: Option<String> = None;
    let mut nb_frames: Option<u64> = None;
    let mut has_audio = false;

    for line in text.lines() {
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        if key == "codec_type" {
            in_video = val == "video";
            if val == "audio" {
                has_audio = true;
            }
            continue;
        }
        if in_video {
            match key {
                "width" if width.is_none() => width = val.parse().ok(),
                "height" if height.is_none() => height = val.parse().ok(),
                "r_frame_rate" if fps.is_none() => fps = Some(val.to_string()),
                "nb_frames" if nb_frames.is_none() => nb_frames = val.parse().ok(),
                _ => {}
            }
        }
    }

    Ok(VideoInfo {
        width: width.ok_or_else(|| io::Error::other("missing video width in ffprobe output"))?,
        height: height
            .ok_or_else(|| io::Error::other("missing video height in ffprobe output"))?,
        fps: fps.unwrap_or_else(|| DEFAULT_FPS.to_string()),
        nb_frames,
        has_audio,
    })
}

/// Spawns `ffmpeg` decoding the input video into raw 8-bit grayscale frames on stdout.
pub fn spawn_decoder(
    input: &Path,
    target_width: usize,
    target_height: usize,
    source_width: usize,
    source_height: usize,
) -> io::Result<(Child, ChildStdout)> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(input);

    if target_width != source_width || target_height != source_height {
        cmd.args(["-vf", &format!("scale={target_width}:{target_height}")]);
    }

    cmd.args(["-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let mut child = cmd.spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("failed to capture ffmpeg decoder stdout"))?;
    Ok((child, stdout))
}

pub struct EncoderConfig<'a> {
    pub output: &'a Path,
    pub audio_source: &'a Path,
    pub has_audio: bool,
    pub out_width: usize,
    pub out_height: usize,
    pub fps: &'a str,
    pub crf: u8,
    pub bitrate: &'a str,
    pub codec: &'a str,
}

/// Spawns `ffmpeg` encoding raw 8-bit grayscale frames from stdin into an MP4,
/// preserving the original audio track when available.
pub fn spawn_encoder(cfg: &EncoderConfig<'_>) -> io::Result<(Child, ChildStdin)> {
    let selected_codec = if cfg.codec == "auto" {
        detect_best_encoder()?
    } else {
        cfg.codec.to_string()
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        &format!("{}x{}", cfg.out_width, cfg.out_height),
        "-r",
        cfg.fps,
        "-i",
        "-",
    ]);

    if cfg.has_audio {
        cmd.arg("-i")
            .arg(cfg.audio_source)
            .args(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]);
    }

    match selected_codec.as_str() {
        "libx264" => {
            cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", &cfg.crf.to_string()]);
        }
        "libopenh264" => {
            cmd.args([
                "-c:v",
                "libopenh264",
                "-profile",
                "high",
                "-coder",
                "cabac",
                "-rc_mode",
                "bitrate",
                "-b:v",
                cfg.bitrate,
            ]);
        }
        "libsvtav1" => {
            cmd.args(["-c:v", "libsvtav1", "-preset", "8", "-crf", &cfg.crf.to_string()]);
        }
        "mpeg4" => {
            cmd.args(["-c:v", "mpeg4", "-q:v", "2"]);
        }
        other => {
            cmd.args(["-c:v", other]);
        }
    }

    cmd.args(["-pix_fmt", "yuv420p"])
        .arg(cfg.output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

    let mut child = cmd.spawn()?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("failed to capture ffmpeg encoder stdin"))?;
    Ok((child, stdin))
}

fn detect_best_encoder() -> io::Result<String> {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()?;
    if !output.status.success() {
        return Ok("mpeg4".to_string());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    for candidate in ["libx264", "libopenh264", "libsvtav1", "mpeg4"] {
        if text.lines().any(|line| line.split_whitespace().nth(1) == Some(candidate)) {
            return Ok(candidate.to_string());
        }
    }
    Ok("mpeg4".to_string())
}

/// Reads up to `batch_capacity` complete frames of `frame_bytes` bytes from `reader`.
/// Returns `Ok(frames_read)`, returning `0` only on clean EOF before any byte of the next frame.
pub fn read_frame_batch(
    reader: &mut impl Read,
    frame_bytes: usize,
    batch_capacity: usize,
    buf: &mut Vec<u8>,
) -> io::Result<usize> {
    buf.resize(frame_bytes * batch_capacity, 0);
    let mut total_read = 0usize;
    while total_read < buf.len() {
        match reader.read(&mut buf[total_read..]) {
            Ok(0) => break,
            Ok(n) => total_read += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }

    let complete_frames = total_read / frame_bytes;
    let remainder = total_read % frame_bytes;
    if remainder != 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("truncated raw frame from ffmpeg ({remainder} trailing bytes)"),
        ));
    }
    buf.truncate(complete_frames * frame_bytes);
    Ok(complete_frames)
}
