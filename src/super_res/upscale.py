"""Video upscaling pipeline with separate extraction, upscaling, and encoding stages."""

import cv2
import hashlib
import json
import logging
import numpy as np
import shutil
import subprocess
from pathlib import Path
from tqdm import tqdm

from .super_resolution import SuperResolution

logger = logging.getLogger(__name__)

# Film grain overlay settings
GRAIN_DIR = Path(__file__).parent.parent.parent / "models" / "grain"
# User should place their own grain overlay file here, or it will be auto-downloaded
# Good free sources: https://www.colorgradingcentral.com/free-film-grain-overlay-4k/
#                    https://freeforvideo.com/free-film-grain-overlays
GRAIN_FILENAME = "Filmgrain_4KDCI_35mm_24fps.mov"

# Constants for caching
FRAME_FORMAT = "jpg"  # jpg for speed and size, png for lossless
JPEG_QUALITY = 95  # High quality JPEG


def _ensure_grain_file() -> Path | None:
    """Find film grain overlay file.

    Looks for any video file in the grain directory. User should download
    a 4K film grain overlay and place it in models/grain/.

    Returns path to grain file, or None if not found.
    """
    GRAIN_DIR.mkdir(parents=True, exist_ok=True)

    # Look for any video file in the grain directory
    for ext in [".mp4", ".mov", ".mkv", ".webm"]:
        for grain_file in GRAIN_DIR.glob(f"*{ext}"):
            logger.info(f"Using film grain overlay: {grain_file.name}")
            return grain_file

    # No grain file found - provide instructions
    logger.warning(
        f"No film grain overlay found in {GRAIN_DIR}\n"
        "To enable grain, download a 4K film grain overlay and place it there.\n"
        "Free sources:\n"
        "  - https://www.colorgradingcentral.com/free-film-grain-overlay-4k/\n"
        "  - https://freeforvideo.com/free-film-grain-overlays\n"
        "  - https://www.holygrain.com/free-film-grain-download/"
    )
    return None


# Standard cinema aspect ratios (width / height)
STANDARD_ASPECT_RATIOS = {
    1.33: "4:3 (Academy)",
    1.37: "1.37:1 (Academy Sound)",
    1.66: "1.66:1 (European)",
    1.78: "16:9 (HDTV)",
    1.85: "1.85:1 (Flat/Theatrical)",
    2.00: "2:1 (Univisium)",
    2.20: "2.20:1 (70mm)",
    2.35: "2.35:1 (Scope)",
    2.39: "2.39:1 (Scope Modern)",
    2.76: "2.76:1 (Ultra Panavision)",
}


def detect_letterbox(frame: np.ndarray, threshold: int = 16, min_content_rows: int = 10) -> tuple[int, int, int, int]:
    """Detect black bars (letterbox/pillarbox) in a frame.

    Args:
        frame: BGR image as numpy array
        threshold: Maximum pixel value to consider as black (handles compression artifacts)
        min_content_rows: Minimum consecutive non-black rows to consider as content

    Returns:
        Tuple of (top, bottom, left, right) crop values in pixels
        These are the number of pixels to remove from each edge
    """
    # Convert to grayscale for faster processing
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    h, w = gray.shape

    # Find top black bar - scan from top until we hit content
    top = 0
    for i in range(h):
        row_max = np.max(gray[i, :])
        if row_max > threshold:
            # Check if this is real content (not just a single bright pixel/noise)
            if i + min_content_rows < h:
                next_rows_max = np.max(gray[i:i + min_content_rows, :])
                if next_rows_max > threshold:
                    top = i
                    break
            else:
                top = i
                break

    # Find bottom black bar - scan from bottom
    bottom = 0
    for i in range(h - 1, -1, -1):
        row_max = np.max(gray[i, :])
        if row_max > threshold:
            if i - min_content_rows >= 0:
                prev_rows_max = np.max(gray[i - min_content_rows:i, :])
                if prev_rows_max > threshold:
                    bottom = h - 1 - i
                    break
            else:
                bottom = h - 1 - i
                break

    # Find left black bar - scan from left
    left = 0
    for i in range(w):
        col_max = np.max(gray[:, i])
        if col_max > threshold:
            left = i
            break

    # Find right black bar - scan from right
    right = 0
    for i in range(w - 1, -1, -1):
        col_max = np.max(gray[:, i])
        if col_max > threshold:
            right = w - 1 - i
            break

    return (top, bottom, left, right)


def snap_to_standard_aspect_ratio(
    width: int,
    height: int,
    tolerance: float = 0.05
) -> tuple[float, str, int, int]:
    """Snap dimensions to nearest standard cinema aspect ratio.

    Args:
        width: Content width after removing black bars
        height: Content height after removing black bars
        tolerance: How close the ratio must be to snap (5% default)

    Returns:
        Tuple of (aspect_ratio, name, adjusted_width, adjusted_height)
        The adjusted dimensions maintain the standard ratio while staying within original bounds
    """
    current_ratio = width / height

    # Find closest standard ratio
    closest_ratio = None
    closest_diff = float('inf')
    closest_name = None

    for ratio, name in STANDARD_ASPECT_RATIOS.items():
        diff = abs(current_ratio - ratio)
        if diff < closest_diff:
            closest_diff = diff
            closest_ratio = ratio
            closest_name = name

    # Check if within tolerance
    if closest_diff / closest_ratio > tolerance:
        # Not close to any standard ratio, use detected ratio
        logger.info(f"Detected aspect ratio {current_ratio:.2f}:1 (non-standard)")
        return (current_ratio, f"{current_ratio:.2f}:1", width, height)

    # Snap to standard ratio - adjust height to match (keeps width, crops height if needed)
    adjusted_height = int(width / closest_ratio)

    # Make sure we don't exceed original height
    if adjusted_height > height:
        # Adjust width instead
        adjusted_width = int(height * closest_ratio)
        adjusted_height = height
    else:
        adjusted_width = width

    # Ensure even dimensions for video encoding
    adjusted_width = adjusted_width - (adjusted_width % 2)
    adjusted_height = adjusted_height - (adjusted_height % 2)

    logger.info(f"Detected aspect ratio {current_ratio:.2f}:1 -> snapped to {closest_name}")

    return (closest_ratio, closest_name, adjusted_width, adjusted_height)


def detect_crop_params(
    video_path: Path,
    num_samples: int = 5,
    threshold: int = 16
) -> dict | None:
    """Detect letterbox/pillarbox and determine crop parameters.

    Samples multiple frames from the video to get consistent crop detection.

    Args:
        video_path: Path to video file
        num_samples: Number of frames to sample for detection
        threshold: Black level threshold

    Returns:
        Dict with crop info: {top, bottom, left, right, width, height, aspect_ratio, aspect_name}
        or None if no significant black bars detected
    """
    # Get video info
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        logger.warning("ffprobe not found, skipping letterbox detection")
        return None

    # Get frame count and dimensions
    cmd = [
        ffprobe, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,duration",
        "-of", "json",
        str(video_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"ffprobe failed: {result.stderr}")
        return None

    import json as json_module
    info = json_module.loads(result.stdout)
    stream = info.get('streams', [{}])[0]
    orig_width = int(stream.get('width', 0))
    orig_height = int(stream.get('height', 0))

    if orig_width == 0 or orig_height == 0:
        return None

    # Get duration for sampling
    duration_str = stream.get('duration')
    if duration_str:
        duration = float(duration_str)
    else:
        # Try container duration
        cmd2 = [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path)
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode == 0:
            format_info = json_module.loads(result2.stdout)
            duration = float(format_info.get('format', {}).get('duration', 0))
        else:
            duration = 0

    if duration <= 0:
        logger.warning("Could not determine video duration")
        return None

    # Sample frames at different points (avoid start/end credits)
    # Sample from 10% to 90% of the video
    sample_times = [
        duration * (0.1 + 0.8 * i / (num_samples - 1))
        for i in range(num_samples)
    ]

    crops = []
    ffmpeg = shutil.which("ffmpeg")

    for t in sample_times:
        # Extract single frame at time t
        cmd = [
            ffmpeg, "-v", "error",
            "-ss", str(t),
            "-i", str(video_path),
            "-vframes", "1",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-"
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0 or len(result.stdout) == 0:
            continue

        # Decode frame
        frame = np.frombuffer(result.stdout, dtype=np.uint8)
        frame = frame.reshape((orig_height, orig_width, 3))

        # Detect letterbox
        crop = detect_letterbox(frame, threshold=threshold)
        crops.append(crop)

    if not crops:
        logger.warning("Could not extract frames for letterbox detection")
        return None

    # Use the minimum crop values (most conservative - don't cut content)
    # But require at least half the samples to agree on significant bars
    top_crops = [c[0] for c in crops]
    bottom_crops = [c[1] for c in crops]
    left_crops = [c[2] for c in crops]
    right_crops = [c[3] for c in crops]

    # Use median for robustness against outliers (opening credits, etc.)
    top = int(np.median(top_crops))
    bottom = int(np.median(bottom_crops))
    left = int(np.median(left_crops))
    right = int(np.median(right_crops))

    # Only crop if bars are significant (> 2% of dimension)
    min_bar_height = orig_height * 0.02
    min_bar_width = orig_width * 0.02

    if top < min_bar_height:
        top = 0
    if bottom < min_bar_height:
        bottom = 0
    if left < min_bar_width:
        left = 0
    if right < min_bar_width:
        right = 0

    # Check if any cropping needed
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        logger.info("No significant letterbox/pillarbox detected")
        return None

    # Calculate content dimensions
    content_width = orig_width - left - right
    content_height = orig_height - top - bottom

    # Snap to standard aspect ratio
    aspect_ratio, aspect_name, final_width, final_height = snap_to_standard_aspect_ratio(
        content_width, content_height
    )

    # Adjust crop to center the snapped dimensions
    width_diff = content_width - final_width
    height_diff = content_height - final_height

    # Add extra crop evenly to both sides
    left += width_diff // 2
    right += width_diff - (width_diff // 2)
    top += height_diff // 2
    bottom += height_diff - (height_diff // 2)

    logger.info(f"Letterbox detected: top={top}, bottom={bottom}, left={left}, right={right}")
    logger.info(f"Content: {orig_width}x{orig_height} -> {final_width}x{final_height} ({aspect_name})")

    return {
        'top': top,
        'bottom': bottom,
        'left': left,
        'right': right,
        'orig_width': orig_width,
        'orig_height': orig_height,
        'width': final_width,
        'height': final_height,
        'aspect_ratio': aspect_ratio,
        'aspect_name': aspect_name,
    }


def _get_cache_fingerprint(video_path: Path) -> dict:
    """Get fingerprint for cache validation (size + duration)."""
    video_path = Path(video_path)
    stat = video_path.stat()

    # Get duration via ffprobe
    duration_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(duration_cmd, capture_output=True, text=True)
    duration = result.stdout.strip() if result.stdout.strip() else "0"

    return {
        "size": stat.st_size,
        "duration": duration,
    }


def _load_cache_meta(cache_file: Path) -> dict | None:
    """Load cache metadata from JSON."""
    if cache_file.exists():
        try:
            with open(cache_file, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return None
    return None


def _save_cache_meta(cache_file: Path, meta: dict):
    """Save cache metadata to JSON."""
    with open(cache_file, "w") as f:
        json.dump(meta, f, indent=2)


def _validate_cache(cache_file: Path, fingerprint: dict, extra: dict = None) -> bool:
    """Check if cached data is still valid."""
    cached = _load_cache_meta(cache_file)
    if not cached:
        return False

    cached_fp = cached.get("fingerprint", {})
    if cached_fp.get("size") != fingerprint.get("size"):
        return False
    if cached_fp.get("duration") != fingerprint.get("duration"):
        return False

    if extra:
        for key, value in extra.items():
            if cached.get(key) != value:
                return False

    return True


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
    crop_params: dict | None = None,
) -> int:
    """Extract all frames from a video using ffmpeg.

    Args:
        video_path: Input video file
        output_dir: Directory to save frames (as frame_XXXXXXXX.jpg)
        start_number: Starting frame number (for resume support)
        crop_params: Optional crop parameters from detect_crop_params()
                     {top, bottom, left, right, width, height}

    Returns:
        Total number of frames extracted (including previously existing)
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    # Cache validation
    cache_file = output_dir / ".cache_meta.json"
    fingerprint = _get_cache_fingerprint(video_path)

    # Check existing frames (support both jpg and png for backwards compat)
    existing_frames = sorted(output_dir.glob(f"frame_*.{FRAME_FORMAT}"))
    if not existing_frames:
        existing_frames = sorted(output_dir.glob("frame_*.png"))

    if existing_frames:
        # Check if cache file exists
        cached = _load_cache_meta(cache_file)
        if cached:
            # Cache exists - validate it matches current source
            if not _validate_cache(cache_file, fingerprint):
                logger.info("Source video changed, clearing cached frames...")
                for f in existing_frames:
                    f.unlink()
                existing_frames = []
                start_number = 0
            else:
                # Cache valid - resume from where we left off
                last_frame = existing_frames[-1].stem
                last_num = int(last_frame.split("_")[1])
                start_number = last_num + 1
                logger.info(f"Found {len(existing_frames)} existing frames, resuming from frame {start_number}")
        else:
            # No cache but frames exist - assume they're valid, create cache later
            last_frame = existing_frames[-1].stem
            last_num = int(last_frame.split("_")[1])
            start_number = last_num + 1
            logger.info(f"Found {len(existing_frames)} existing frames (no cache), resuming from frame {start_number}")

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
        # Ensure cache is saved (in case it was missing)
        if not cache_file.exists():
            _save_cache_meta(cache_file, {
                "fingerprint": fingerprint,
                "frame_count": len(existing_frames),
                "format": FRAME_FORMAT,
            })
        return len(existing_frames)

    # Use ffmpeg to extract frames
    # -start_number sets the starting frame number for output
    # -ss seeks to the start position (faster than frame-by-frame skip)
    start_time = start_number / fps

    # Use JPEG with high quality for speed and reasonable file size
    output_pattern = f"frame_%08d.{FRAME_FORMAT}"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-ss", str(start_time),
        "-i", str(video_path),
        "-start_number", str(start_number),
    ]

    # Add crop filter if letterbox removal requested
    if crop_params:
        # ffmpeg crop filter: crop=w:h:x:y
        crop_w = crop_params['width']
        crop_h = crop_params['height']
        crop_x = crop_params['left']
        crop_y = crop_params['top']
        cmd.extend(["-vf", f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}"])
        logger.info(f"Cropping to {crop_w}x{crop_h} (removing letterbox)")

    cmd.extend([
        "-q:v", "2",  # High quality JPEG (1-31, lower is better)
        str(output_dir / output_pattern),
    ])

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
        current_count = len(list(output_dir.glob(f"frame_*.{FRAME_FORMAT}")))
        if current_count > last_count:
            pbar.update(current_count - last_count)
            last_count = current_count

    stderr_thread.join(timeout=5)

    # Final count
    final_count = len(list(output_dir.glob(f"frame_*.{FRAME_FORMAT}")))
    pbar.update(final_count - last_count)
    pbar.close()

    if process.returncode != 0:
        stderr = b"".join(stderr_output).decode(errors='replace')
        logger.error(f"ffmpeg failed: {stderr[-500:]}")
        return 0

    # Save cache metadata for future validation
    _save_cache_meta(cache_file, {
        "fingerprint": fingerprint,
        "frame_count": final_count,
        "format": FRAME_FORMAT,
    })

    logger.info(f"Extracted {final_count} frames to {output_dir}")
    return final_count


def upscale_frames(
    input_dir: Path,
    output_dir: Path,
    super_res: SuperResolution,
    target_width: int,
    target_height: int,
    sequence_length: int = 30,
    frame_range: tuple[int, int] | None = None,
) -> int:
    """Upscale frames from input directory to output directory.

    Args:
        input_dir: Directory with low-res frames (frame_XXXXXXXX.jpg)
        output_dir: Directory to save upscaled frames
        super_res: SuperResolution model instance
        target_width: Target output width (e.g., 2880 for 4:3, 3840 for 16:9)
        target_height: Target output height (e.g., 2160)
        sequence_length: Frames to process together
        frame_range: Optional (start, end) frame range for experimenting

    Returns:
        Number of frames processed
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get all input frames (support both jpg and png)
    input_frames = sorted(input_dir.glob(f"frame_*.{FRAME_FORMAT}"))
    if not input_frames:
        input_frames = sorted(input_dir.glob("frame_*.png"))
    if not input_frames:
        logger.error(f"No frames found in {input_dir}")
        return 0

    # Filter to frame range if specified (for experimenting)
    if frame_range:
        start_frame, end_frame = frame_range
        input_frames = [
            f for f in input_frames
            if start_frame <= int(f.stem.split("_")[1]) < end_frame
        ]
        logger.info(f"Experiment mode: processing frames {start_frame} to {end_frame} ({len(input_frames)} frames)")

    total_frames = len(input_frames)
    logger.info(f"Found {total_frames} frames to upscale")
    logger.info(f"Target resolution: {target_width}x{target_height}")

    # Check which frames are already done (match by stem, output as jpg)
    existing_output = {f.stem for f in output_dir.glob(f"frame_*.{FRAME_FORMAT}")}
    if not existing_output:
        existing_output = {f.stem for f in output_dir.glob("frame_*.png")}
    frames_to_process = [f for f in input_frames if f.stem not in existing_output]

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

        # Resize to target and save as JPEG
        for frame_path, upscaled_frame in zip(batch_paths, upscaled):
            # Resize to target 1080p resolution
            if upscaled_frame.shape[1] != target_width or upscaled_frame.shape[0] != target_height:
                upscaled_frame = cv2.resize(
                    upscaled_frame,
                    (target_width, target_height),
                    interpolation=cv2.INTER_LANCZOS4
                )

            # Save as JPEG with high quality
            output_path = output_dir / f"{frame_path.stem}.{FRAME_FORMAT}"
            cv2.imwrite(str(output_path), upscaled_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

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
    dar: float = None,
    grain_enabled: bool = False,
    grain_intensity: float = 0.4,
) -> bool:
    """Combine frames into a video file optimized for VLC/mpv playback.

    Args:
        frames_dir: Directory containing frame_XXXXXXXX.jpg files
        output_video: Output video path
        fps_str: Frame rate as fraction string (e.g., "30000/1001")
        dar: Display aspect ratio (e.g., 1.78 for 16:9, 1.33 for 4:3)
        grain_enabled: Whether to overlay film grain
        grain_intensity: Grain blend opacity (0.0-1.0)

    Returns:
        True if successful
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    frames_dir = Path(frames_dir)
    output_video = Path(output_video)

    # Count frames (support both jpg and png)
    frame_files = sorted(frames_dir.glob(f"frame_*.{FRAME_FORMAT}"))
    frame_ext = FRAME_FORMAT
    if not frame_files:
        frame_files = sorted(frames_dir.glob("frame_*.png"))
        frame_ext = "png"
    if not frame_files:
        logger.error(f"No frames found in {frames_dir}")
        return False

    logger.info(f"Combining {len(frame_files)} frames into video at {fps_str} fps...")

    # Get frame dimensions from first frame (needed for grain scaling)
    first_frame = cv2.imread(str(frame_files[0]))
    if first_frame is None:
        logger.error(f"Could not read first frame: {frame_files[0]}")
        return False
    frame_height, frame_width = first_frame.shape[:2]
    logger.info(f"Frame dimensions: {frame_width}x{frame_height}")

    # Create a concat file listing all frames (handles non-sequential frame numbers)
    concat_file = frames_dir / "_concat_list.txt"
    with open(concat_file, "w") as f:
        for frame_path in frame_files:
            # Use forward slashes and escape single quotes for ffmpeg
            f.write(f"file '{frame_path.name}'\n")

    # Check for grain overlay
    grain_path = None
    if grain_enabled:
        grain_path = _ensure_grain_file()
        if grain_path:
            logger.info(f"Film grain overlay enabled (intensity: {grain_intensity})")
        else:
            logger.warning("Film grain disabled (overlay not available)")

    # Build ffmpeg command with VLC/mpv optimized encoding
    # - Using concat demuxer to handle non-sequential frame numbers
    # - H.264 High Profile for best compatibility
    # - CRF 18 for high quality
    # - slower preset for better compression
    # - faststart for streaming/seeking
    # - bt709 colorspace for HD content
    ffmpeg_cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-r", fps_str,
        "-i", str(concat_file),
    ]

    # Add grain overlay as second input if enabled
    if grain_path:
        ffmpeg_cmd.extend([
            "-stream_loop", "-1",  # Loop grain indefinitely
            "-i", str(grain_path),
        ])
        # Filter: crop grain to match main video dimensions (assumes grain is >= video size)
        # Use overlay blend mode for film-like grain that affects highlights/shadows differently
        # Crop from center of grain to preserve grain quality (no scaling artifacts)
        filter_complex = (
            f"[0:v]setpts=PTS-STARTPTS[main];"
            f"[1:v]crop={frame_width}:{frame_height}:(in_w-{frame_width})/2:(in_h-{frame_height})/2,"
            f"setpts=PTS-STARTPTS[grain];"
            f"[main][grain]blend=all_mode=overlay:all_opacity={grain_intensity}[out]"
        )
        ffmpeg_cmd.extend(["-filter_complex", filter_complex, "-map", "[out]"])

    ffmpeg_cmd.extend([
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.1",
        "-preset", "slower",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-movflags", "+faststart",
    ])

    # Add display aspect ratio if specified
    if dar:
        if dar > 1.5:  # 16:9
            ffmpeg_cmd.extend(["-aspect", "16:9"])
        else:  # 4:3
            ffmpeg_cmd.extend(["-aspect", "4:3"])

    ffmpeg_cmd.append(str(output_video))

    logger.info("Encoding video from frames (VLC/mpv optimized)...")
    result = subprocess.run(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Clean up concat file
    if concat_file.exists():
        concat_file.unlink()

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
    enable_color_stabilization: bool = True,
    color_stab_ema_alpha: float = 0.3,
    color_stab_flow_threshold: float = 50.0,
    frame_range: tuple[int, int] | None = None,
    grain_enabled: bool = False,
    grain_intensity: float = 0.4,
    autocrop: bool = True,
) -> bool:
    """Full pipeline: extract frames, upscale, chroma stabilization, encode, mux.

    Directory structure:
        movie_dir/
            low_res_frames/     - Extracted source frames
            frames/             - Upscaled frames at 4K
            stabilized/         - Chroma-stabilized frames (LAB + flow EMA)
            video_only.mkv      - Encoded video (temp)
            MovieName.mkv       - Final output with audio/subs

    Args:
        input_video: Input video file
        output_video: Output video file
        super_res: SuperResolution instance
        sequence_length: Frames to process together
        enable_color_stabilization: Whether to apply chroma stabilization
        color_stab_ema_alpha: EMA smoothing factor (0-1). Lower = more smoothing.
        color_stab_flow_threshold: Max flow magnitude to trust (pixels).
        frame_range: Optional (start, end) frame range for experimenting
        grain_enabled: Whether to add film grain overlay
        grain_intensity: Film grain blend intensity (0.0-1.0)
        autocrop: Automatically detect and remove letterbox/pillarbox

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
    stabilized_dir = movie_dir / "stabilized"
    temp_video = movie_dir / "video_only.mkv"

    # Get video properties
    fps_str = _get_exact_fps(input_video)

    # Detect letterbox/pillarbox and determine crop
    crop_params = None
    detected_aspect = None
    if autocrop:
        logger.info("=" * 60)
        logger.info("Detecting letterbox/pillarbox...")
        logger.info("=" * 60)
        crop_params = detect_crop_params(input_video)
        if crop_params:
            detected_aspect = crop_params['aspect_ratio']
            logger.info(f"Will crop to {crop_params['width']}x{crop_params['height']} ({crop_params['aspect_name']})")
        else:
            logger.info("No letterbox detected, using full frame")

    # Get display aspect ratio (use detected if available, otherwise from metadata)
    if detected_aspect:
        dar = detected_aspect
    else:
        dar = _get_display_aspect_ratio(input_video)

    # Determine target resolution based on aspect ratio (1080p output)
    # Use detected aspect ratio to calculate proper 1080p dimensions
    if detected_aspect:
        # Calculate 1080p dimensions maintaining detected aspect ratio
        # Height is 1080, width is calculated from aspect ratio
        target_h = 1080
        target_w = int(target_h * detected_aspect)
        # Ensure even dimensions
        target_w = target_w - (target_w % 2)
        logger.info(f"Target: {target_w}x{target_h} ({crop_params['aspect_name']})")
    elif dar and dar > 1.5:  # 16:9
        target_w, target_h = 1920, 1080
        logger.info(f"Detected 16:9 aspect ratio (DAR={dar:.2f}) -> 1920x1080 (1080p)")
    else:  # 4:3
        target_w, target_h = 1440, 1080
        dar_str = f"{dar:.2f}" if dar else "unknown"
        logger.info(f"Detected 4:3 aspect ratio (DAR={dar_str}) -> 1440x1080 (1080p)")

    # Stage 1: Extract frames (with optional letterbox cropping)
    logger.info("=" * 60)
    logger.info("Stage 1: Extracting frames from video")
    if crop_params:
        logger.info(f"Cropping letterbox: {crop_params['orig_width']}x{crop_params['orig_height']} -> {crop_params['width']}x{crop_params['height']}")
    logger.info("=" * 60)
    frame_count = extract_frames(input_video, low_res_dir, crop_params=crop_params)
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
        frame_range,
    )
    if upscaled_count == 0:
        logger.error("Upscaling failed")
        return False

    # Stage 3: Chroma stabilization (LAB space + optical flow EMA)
    final_frames_dir = upscaled_dir
    if enable_color_stabilization:
        logger.info("=" * 60)
        logger.info("Stage 3: Chroma stabilization (LAB + flow-guided EMA)")
        logger.info(f"EMA alpha: {color_stab_ema_alpha}, flow threshold: {color_stab_flow_threshold}")
        logger.info("=" * 60)
        try:
            from .chroma_stabilization import ChromaStabilization
            stabilizer = ChromaStabilization(
                ema_alpha=color_stab_ema_alpha,
                flow_threshold=color_stab_flow_threshold,
            )
            stabilized_count = stabilizer.process_frames(
                upscaled_dir,
                stabilized_dir,
                pattern=f"frame_*.{FRAME_FORMAT}",
            )
            if stabilized_count > 0:
                final_frames_dir = stabilized_dir
                logger.info(f"Applied chroma stabilization to {stabilized_count} frames")
            else:
                logger.warning("Chroma stabilization produced no frames, using upscaled frames")
        except Exception as e:
            logger.warning(f"Chroma stabilization failed: {e}, using upscaled frames")
            import traceback
            traceback.print_exc()

    # Stage 4: Encode video (with optional film grain)
    logger.info("=" * 60)
    logger.info("Stage 4: Encoding video from frames")
    if grain_enabled:
        logger.info(f"Film grain overlay enabled (intensity: {grain_intensity})")
    logger.info("=" * 60)
    if not frames_to_video(
        final_frames_dir, temp_video, fps_str, dar,
        grain_enabled=grain_enabled,
        grain_intensity=grain_intensity,
    ):
        logger.error("Video encoding failed")
        return False

    # Stage 5: Mux audio/subtitles
    logger.info("=" * 60)
    logger.info("Stage 5: Muxing audio and subtitles")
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
    if enable_color_stabilization and final_frames_dir == stabilized_dir:
        logger.info(f"Color-stabilized frames: {stabilized_dir}")
    logger.info("You can delete the frame directories to save space.")
    logger.info("=" * 60)

    return True
