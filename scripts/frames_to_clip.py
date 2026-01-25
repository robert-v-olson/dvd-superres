#!/usr/bin/env python
"""Create a video clip from a range of frames in a directory.

Usage:
    python scripts/frames_to_clip.py <frames_dir> <output.mkv> --start 1000 --end 1300
    python scripts/frames_to_clip.py E:/movies/MyMovie/frames output.mkv --start 50000 --count 300
    python scripts/frames_to_clip.py frames/ output.mkv --grain --grain-intensity 0.4
"""

import argparse
import subprocess
import shutil
import sys
from pathlib import Path

# Default grain directory (same as upscale.py)
GRAIN_DIR = Path(__file__).parent.parent / "models" / "grain"


def find_grain_file() -> Path | None:
    """Find film grain overlay file in models/grain/."""
    if not GRAIN_DIR.exists():
        return None
    for ext in [".mp4", ".mov", ".mkv", ".webm"]:
        for grain_file in GRAIN_DIR.glob(f"*{ext}"):
            return grain_file
    return None


def main():
    parser = argparse.ArgumentParser(description="Create video from frame range")
    parser.add_argument("frames_dir", type=Path, help="Directory containing frames")
    parser.add_argument("output", type=Path, help="Output video file")
    parser.add_argument("--start", type=int, default=0, help="Start frame number")
    parser.add_argument("--end", type=int, default=None, help="End frame number (exclusive)")
    parser.add_argument("--count", type=int, default=None, help="Number of frames (alternative to --end)")
    parser.add_argument("--fps", type=str, default="30000/1001", help="Frame rate (default: 29.97)")
    parser.add_argument("--pattern", type=str, default="frame_*.jpg", help="Frame file pattern")
    parser.add_argument("--crf", type=int, default=18, help="CRF quality (lower=better, default: 18)")
    parser.add_argument("--grain", action="store_true", help="Add film grain overlay")
    parser.add_argument("--grain-intensity", type=float, default=0.4, help="Grain blend intensity (0.0-1.0, default: 0.4)")
    parser.add_argument("--grain-file", type=Path, default=None, help="Custom grain file (default: auto-detect from models/grain/)")

    args = parser.parse_args()

    # Find ffmpeg
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("Error: ffmpeg not found on PATH")
        sys.exit(1)

    # Get all frames
    frames_dir = args.frames_dir
    if not frames_dir.exists():
        print(f"Error: Directory not found: {frames_dir}")
        sys.exit(1)

    frame_files = sorted(frames_dir.glob(args.pattern))
    if not frame_files:
        print(f"Error: No frames matching '{args.pattern}' in {frames_dir}")
        sys.exit(1)

    print(f"Found {len(frame_files)} total frames")

    # Determine range
    start = args.start
    if args.count:
        end = start + args.count
    elif args.end:
        end = args.end
    else:
        end = len(frame_files)

    # Filter frames by number
    selected_frames = []
    for f in frame_files:
        try:
            # Extract frame number from filename (e.g., frame_00001234.jpg -> 1234)
            num = int(f.stem.split("_")[1])
            if start <= num < end:
                selected_frames.append(f)
        except (IndexError, ValueError):
            continue

    if not selected_frames:
        print(f"Error: No frames in range {start}-{end}")
        sys.exit(1)

    selected_frames.sort()
    print(f"Selected {len(selected_frames)} frames (#{start} to #{end-1})")

    # Get frame dimensions from first frame
    import cv2
    first_frame = cv2.imread(str(selected_frames[0]))
    if first_frame is None:
        print(f"Error: Could not read first frame: {selected_frames[0]}")
        sys.exit(1)
    frame_height, frame_width = first_frame.shape[:2]
    print(f"Frame dimensions: {frame_width}x{frame_height}")

    # Find grain file if requested
    grain_path = None
    if args.grain:
        grain_path = args.grain_file or find_grain_file()
        if grain_path and grain_path.exists():
            print(f"Using grain overlay: {grain_path.name} (intensity: {args.grain_intensity})")
        else:
            print(f"Warning: Grain requested but no grain file found in {GRAIN_DIR}")
            print("Place a grain overlay video (mp4/mov/mkv) in that directory")
            grain_path = None

    # Create concat file
    concat_file = frames_dir / "_temp_concat.txt"
    with open(concat_file, "w") as f:
        for frame_path in selected_frames:
            f.write(f"file '{frame_path.name}'\n")

    # Build ffmpeg command
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-r", args.fps,
        "-i", str(concat_file),
    ]

    # Add grain overlay as second input if enabled
    if grain_path:
        cmd.extend([
            "-stream_loop", "-1",  # Loop grain indefinitely
            "-i", str(grain_path),
        ])
        # Crop grain from center to match frame dimensions (no scaling)
        filter_complex = (
            f"[0:v]setpts=PTS-STARTPTS[main];"
            f"[1:v]crop={frame_width}:{frame_height}:(in_w-{frame_width})/2:(in_h-{frame_height})/2,"
            f"setpts=PTS-STARTPTS[grain];"
            f"[main][grain]blend=all_mode=overlay:all_opacity={args.grain_intensity}[out]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[out]"])

    cmd.extend([
        "-c:v", "libx264",
        "-profile:v", "high",
        "-preset", "medium",
        "-crf", str(args.crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(args.output),
    ])

    print(f"Creating video: {args.output}")
    print(f"FPS: {args.fps}, CRF: {args.crf}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    # Cleanup
    concat_file.unlink()

    if result.returncode != 0:
        print(f"Error: ffmpeg failed")
        print(result.stderr[-1000:] if result.stderr else "")
        sys.exit(1)

    # Show output info
    print(f"Done! Output: {args.output}")
    if args.output.exists():
        size_mb = args.output.stat().st_size / (1024 * 1024)
        print(f"Size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
