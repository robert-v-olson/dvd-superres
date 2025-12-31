"""Video upscaling pipeline with separate extraction, upscaling, and encoding stages."""

import cv2
import numpy as np
import logging
import shutil
import subprocess
from pathlib import Path
from tqdm import tqdm

from .super_resolution import SuperResolution

logger = logging.getLogger(__name__)


def _get_exact_fps(video_path: Path) -> str:
    """Get exact frame rate as a fraction string (e.g., '30000/1001')."""
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    fps_str = result.stdout.strip().rstrip(",")
    if not fps_str:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return str(fps)
    return fps_str


def _get_display_aspect_ratio(video_path: Path) -> float:
    """Get the Display Aspect Ratio (DAR) of a video.

    Returns 4:3 (1.33) or 16:9 (1.78) based on metadata.
    """
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=display_aspect_ratio",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    dar_str = result.stdout.strip()

    if dar_str and ":" in dar_str:
        try:
            w, h = dar_str.split(":")
            return float(w) / float(h)
        except (ValueError, ZeroDivisionError):
            pass

    # Try SAR * width/height
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=sample_aspect_ratio,width,height",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    parts = result.stdout.strip().split(",")

    if len(parts) >= 3:
        try:
            sar_str, width, height = parts[0], int(parts[1]), int(parts[2])
            if ":" in sar_str:
                sar_w, sar_h = sar_str.split(":")
                sar = float(sar_w) / float(sar_h)
                return (width * sar) / height
        except (ValueError, ZeroDivisionError):
            pass

    return 4.0 / 3.0  # Default to 4:3


def extract_frames(
    video_path: Path,
    output_dir: Path,
    start_number: int = 0,
) -> int:
    """Extract all frames from a video using ffmpeg.

    Args:
        video_path: Input video file
        output_dir: Directory to save frames (as frame_XXXXXXXX.png)
        start_number: Starting frame number (for resume support)

    Returns:
        Total number of frames extracted (including previously existing)
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    # Check existing frames
    existing_frames = sorted(output_dir.glob("frame_*.png"))
    if existing_frames:
        # Get the highest frame number
        last_frame = existing_frames[-1].stem
        last_num = int(last_frame.split("_")[1])
        start_number = last_num + 1
        logger.info(f"Found {len(existing_frames)} existing frames, resuming from frame {start_number}")

    # Get duration
    duration_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(duration_cmd, capture_output=True, text=True)
    duration = float(result.stdout.strip()) if result.stdout.strip() else 0

    # Get fps
    fps_cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(fps_cmd, capture_output=True, text=True)
    fps_str = result.stdout.strip().rstrip(",")
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / float(den)
    else:
        fps = float(fps_str) if fps_str else 30.0

    total_frames = int(duration * fps)
    logger.info(f"Extracting frames from {video_path.name}")
    logger.info(f"Duration: {duration:.1f}s, FPS: {fps:.2f}, Expected frames: {total_frames}")

    if start_number >= total_frames:
        logger.info("All frames already extracted")
        return len(existing_frames)

    # Use ffmpeg to extract frames
    # -start_number sets the starting frame number for output
    # -ss seeks to the start position (faster than frame-by-frame skip)
    start_time = start_number / fps

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-ss", str(start_time),
        "-i", str(video_path),
        "-start_number", str(start_number),
        "-q:v", "1",  # High quality PNG
        str(output_dir / "frame_%08d.png"),
    ]

    logger.info(f"Running ffmpeg frame extraction (starting at {start_time:.1f}s)...")

    # Run with progress monitoring
    # Use a thread to drain stderr to prevent blocking
    import threading
    stderr_output = []

    def drain_stderr(pipe, output_list):
        for line in pipe:
            output_list.append(line)
        pipe.close()

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    stderr_thread = threading.Thread(target=drain_stderr, args=(process.stderr, stderr_output))
    stderr_thread.daemon = True
    stderr_thread.start()

    # Monitor progress by counting output files
    pbar = tqdm(total=total_frames, initial=start_number, desc="Extracting frames")
    last_count = start_number

    while process.poll() is None:
        import time
        time.sleep(1)
        current_count = len(list(output_dir.glob("frame_*.png")))
        if current_count > last_count:
            pbar.update(current_count - last_count)
            last_count = current_count

    stderr_thread.join(timeout=5)

    # Final count
    final_count = len(list(output_dir.glob("frame_*.png")))
    pbar.update(final_count - last_count)
    pbar.close()

    if process.returncode != 0:
        stderr = b"".join(stderr_output).decode(errors='replace')
        logger.error(f"ffmpeg failed: {stderr[-500:]}")
        return 0

    logger.info(f"Extracted {final_count} frames to {output_dir}")
    return final_count


def upscale_frames(
    input_dir: Path,
    output_dir: Path,
    super_res: SuperResolution,
    target_width: int,
    target_height: int,
    sequence_length: int = 30,
) -> int:
    """Upscale frames from input directory to output directory.

    Args:
        input_dir: Directory with low-res frames (frame_XXXXXXXX.png)
        output_dir: Directory to save upscaled frames
        super_res: SuperResolution model instance
        target_width: Target output width (e.g., 1440 for 4:3, 1920 for 16:9)
        target_height: Target output height (e.g., 1080)
        sequence_length: Frames to process together

    Returns:
        Number of frames processed
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get all input frames
    input_frames = sorted(input_dir.glob("frame_*.png"))
    if not input_frames:
        logger.error(f"No frames found in {input_dir}")
        return 0

    total_frames = len(input_frames)
    logger.info(f"Found {total_frames} frames to upscale")
    logger.info(f"Target resolution: {target_width}x{target_height}")

    # Check which frames are already done
    existing_output = set(f.name for f in output_dir.glob("frame_*.png"))
    frames_to_process = [f for f in input_frames if f.name not in existing_output]

    if not frames_to_process:
        logger.info("All frames already upscaled")
        return total_frames

    logger.info(f"Frames already done: {len(existing_output)}, remaining: {len(frames_to_process)}")

    import torch

    pbar = tqdm(total=total_frames, initial=len(existing_output), desc="Upscaling frames")
    processed = len(existing_output)

    # Process in batches
    for i in range(0, len(frames_to_process), sequence_length):
        batch_paths = frames_to_process[i:i + sequence_length]

        # Load frames
        frames = []
        for frame_path in batch_paths:
            img = cv2.imread(str(frame_path))
            if img is not None:
                frames.append(img)

        if not frames:
            continue

        # Upscale
        upscaled = super_res.upscale_sequence(frames)

        # Resize to target and save
        for frame_path, upscaled_frame in zip(batch_paths, upscaled):
            # Resize to target 1080p resolution
            if upscaled_frame.shape[1] != target_width or upscaled_frame.shape[0] != target_height:
                upscaled_frame = cv2.resize(
                    upscaled_frame,
                    (target_width, target_height),
                    interpolation=cv2.INTER_LANCZOS4
                )

            output_path = output_dir / frame_path.name
            cv2.imwrite(str(output_path), upscaled_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        processed += len(frames)
        pbar.update(len(frames))

        # Clear GPU cache periodically
        if (i // sequence_length) % 10 == 0:
            torch.cuda.empty_cache()

    pbar.close()
    logger.info(f"Upscaled {processed} frames")
    return processed


def frames_to_video(
    frames_dir: Path,
    output_video: Path,
    fps_str: str,
) -> bool:
    """Combine PNG frames into a video file.

    Args:
        frames_dir: Directory containing frame_XXXXXXXX.png files
        output_video: Output video path
        fps_str: Frame rate as fraction string (e.g., "30000/1001")

    Returns:
        True if successful
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    frames_dir = Path(frames_dir)
    output_video = Path(output_video)

    # Count frames
    frame_files = sorted(frames_dir.glob("frame_*.png"))
    if not frame_files:
        logger.error(f"No frames found in {frames_dir}")
        return False

    logger.info(f"Combining {len(frame_files)} frames into video at {fps_str} fps...")

    ffmpeg_cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-framerate", fps_str,
        "-i", str(frames_dir / "frame_%08d.png"),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        str(output_video),
    ]

    logger.info("Encoding video from frames...")
    result = subprocess.run(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if result.returncode != 0:
        stderr = result.stderr.decode() if result.stderr else ""
        logger.error(f"ffmpeg failed: {stderr[-500:]}")
        return False

    logger.info(f"Created video: {output_video}")
    return True


def mux_audio_subs(
    video_file: Path,
    source_file: Path,
    output_file: Path,
) -> bool:
    """Mux upscaled video with audio and subtitles from source.

    Args:
        video_file: Upscaled video (video track only)
        source_file: Original file with audio and subtitles
        output_file: Final output with all tracks

    Returns:
        True if successful
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    video_file = Path(video_file)
    source_file = Path(source_file)
    output_file = Path(output_file)

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-i", str(video_file),
        "-i", str(source_file),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-map", "1:s?",
        "-c:v", "copy",
        "-c:a", "copy",
        "-c:s", "copy",
        "-shortest",  # Stop when shortest stream ends
        str(output_file),
    ]

    logger.info(f"Muxing: {output_file}")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if result.returncode != 0:
        stderr = result.stderr.decode() if result.stderr else ""
        logger.error(f"Muxing failed: {stderr[-500:]}")
        return False

    # Verify output
    probe_cmd = ["ffprobe", "-hide_banner", "-show_streams", "-select_streams", "a", str(output_file)]
    probe_result = subprocess.run(probe_cmd, capture_output=True, text=True)
    audio_count = probe_result.stdout.count("[STREAM]")

    probe_cmd[4] = "s"
    probe_result = subprocess.run(probe_cmd, capture_output=True, text=True)
    sub_count = probe_result.stdout.count("[STREAM]")

    logger.info(f"Output: {audio_count} audio tracks, {sub_count} subtitle tracks")
    return True


def upscale_video(
    input_video: Path,
    output_video: Path,
    super_res: SuperResolution,
    sequence_length: int = 30,
) -> bool:
    """Full pipeline: extract frames, upscale, encode, mux.

    Directory structure:
        movie_dir/
            low_res_frames/     - Extracted source frames
            frames/             - Upscaled frames at 1080p
            video_only.mkv      - Encoded video (temp)
            MovieName.mkv       - Final output with audio/subs

    Args:
        input_video: Input video file
        output_video: Output video file
        super_res: SuperResolution instance
        sequence_length: Frames to process together

    Returns:
        True if successful
    """
    input_video = Path(input_video)
    output_video = Path(output_video)
    movie_dir = output_video.parent
    movie_dir.mkdir(parents=True, exist_ok=True)

    # Directory structure
    low_res_dir = movie_dir / "low_res_frames"
    upscaled_dir = movie_dir / "frames"
    temp_video = movie_dir / "video_only.mkv"

    # Get video properties
    fps_str = _get_exact_fps(input_video)
    dar = _get_display_aspect_ratio(input_video)

    # Determine target resolution based on aspect ratio
    if dar and dar > 1.5:  # 16:9
        target_w, target_h = 1920, 1080
        logger.info(f"Detected 16:9 aspect ratio (DAR={dar:.2f}) -> 1920x1080")
    else:  # 4:3
        target_w, target_h = 1440, 1080
        dar_str = f"{dar:.2f}" if dar else "unknown"
        logger.info(f"Detected 4:3 aspect ratio (DAR={dar_str}) -> 1440x1080")

    # Stage 1: Extract frames
    logger.info("=" * 60)
    logger.info("Stage 1: Extracting frames from video")
    logger.info("=" * 60)
    frame_count = extract_frames(input_video, low_res_dir)
    if frame_count == 0:
        logger.error("Frame extraction failed")
        return False

    # Stage 2: Upscale frames
    logger.info("=" * 60)
    logger.info("Stage 2: Upscaling frames")
    logger.info("=" * 60)
    upscaled_count = upscale_frames(
        low_res_dir,
        upscaled_dir,
        super_res,
        target_w,
        target_h,
        sequence_length,
    )
    if upscaled_count == 0:
        logger.error("Upscaling failed")
        return False

    # Stage 3: Encode video
    logger.info("=" * 60)
    logger.info("Stage 3: Encoding video from frames")
    logger.info("=" * 60)
    if not frames_to_video(upscaled_dir, temp_video, fps_str):
        logger.error("Video encoding failed")
        return False

    # Stage 4: Mux audio/subtitles
    logger.info("=" * 60)
    logger.info("Stage 4: Muxing audio and subtitles")
    logger.info("=" * 60)
    if not mux_audio_subs(temp_video, input_video, output_video):
        logger.error("Muxing failed")
        return False

    # Cleanup temp video
    if temp_video.exists():
        temp_video.unlink()

    logger.info("=" * 60)
    logger.info(f"Complete! Output: {output_video}")
    logger.info(f"Low-res frames: {low_res_dir}")
    logger.info(f"Upscaled frames: {upscaled_dir}")
    logger.info("You can delete the frame directories to save space.")
    logger.info("=" * 60)

    return True
