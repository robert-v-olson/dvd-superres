"""Burn upscaled MKV to UHD Blu-ray disc.

Creates a UHD Blu-ray compatible structure from an MKV file and optionally burns it.

UHD Blu-ray supports:
- Video: H.265 (HEVC) Main 10 up to 100 Mbps
- Audio: AC3, DTS, DTS-HD MA, TrueHD, PCM
- Subtitles: PGS (converted from VobSub)
- Resolution: Up to 3840x2160 (native 4K)

For 4x upscaled DVD (720x480 -> 2880x1920), this preserves full resolution.

Usage:
    python burn_bluray.py input.mkv [--output OUTPUT_DIR] [--burn] [--title "Movie Title"]
"""

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_video_info(input_file: Path) -> dict:
    """Get video information using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(input_file),
    ]

    import json
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    return json.loads(result.stdout)


def create_bluray_compatible_video(
    input_file: Path,
    output_file: Path,
    video_bitrate: str = "50M",
    audio_bitrate: str = "640k",
) -> bool:
    """Convert MKV to UHD Blu-ray compatible format.

    UHD Blu-ray spec:
    - Video: HEVC Main 10 Profile, Level 5.1, up to 100 Mbps
    - Audio: AC3/DTS at 640+ kbps, or lossless (TrueHD, DTS-HD MA)
    - Container: M2TS (MPEG-2 Transport Stream)
    - Resolution: Up to 3840x2160

    For 4x upscaled DVD (2880x1920), we keep native resolution.

    Args:
        input_file: Source MKV file
        output_file: Output M2TS file
        video_bitrate: Target video bitrate (default 50M for high quality UHD)
        audio_bitrate: Target audio bitrate for AC3

    Returns:
        True if successful
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    # Get input info
    info = get_video_info(input_file)

    # Find video stream
    video_stream = None
    audio_streams = []
    subtitle_streams = []

    for stream in info.get("streams", []):
        if stream["codec_type"] == "video" and video_stream is None:
            video_stream = stream
        elif stream["codec_type"] == "audio":
            audio_streams.append(stream)
        elif stream["codec_type"] == "subtitle":
            subtitle_streams.append(stream)

    if not video_stream:
        raise RuntimeError("No video stream found in input")

    width = int(video_stream.get("width", 1920))
    height = int(video_stream.get("height", 1080))

    logger.info(f"Input video: {width}x{height}")
    logger.info(f"Audio tracks: {len(audio_streams)}")
    logger.info(f"Subtitle tracks: {len(subtitle_streams)}")

    # UHD BD supports up to 3840x2160 - no scaling needed for 4x upscaled DVD
    # 4x DVD = 2880x1920 which fits within UHD BD spec

    # Build ffmpeg command
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-i", str(input_file),
    ]

    # Video encoding - HEVC Main 10 for UHD BD
    # Ensure even dimensions
    video_filters = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]

    cmd.extend([
        "-map", "0:v:0",
        "-c:v", "libx265",
        "-profile:v", "main10",
        "-level:v", "5.1",  # UHD BD requirement
        "-b:v", video_bitrate,
        "-maxrate", video_bitrate,
        "-bufsize", "50M",
        "-preset", "slow",  # Better quality
        "-pix_fmt", "yuv420p10le",  # 10-bit for UHD BD
        "-x265-params", "hdr-opt=0:repeat-headers=1:annexb=1:aud=1",
        "-tag:v", "hvc1",  # Required for compatibility
        "-vf", ",".join(video_filters),
    ])

    # Audio - keep original codec if compatible, otherwise convert to AC3
    for i, audio in enumerate(audio_streams):
        cmd.extend(["-map", f"0:a:{i}"])

    if audio_streams:
        # Check if audio is already BD-compatible
        first_audio_codec = audio_streams[0].get("codec_name", "").lower()
        if first_audio_codec in ["ac3", "eac3", "dts", "truehd", "pcm_s16le", "pcm_s24le"]:
            # Keep original audio
            cmd.extend(["-c:a", "copy"])
            logger.info(f"Keeping original audio: {first_audio_codec}")
        else:
            # Convert to AC3
            cmd.extend([
                "-c:a", "ac3",
                "-b:a", audio_bitrate,
                "-ar", "48000",
            ])

    # Subtitles - ffmpeg can't encode PGS, so we skip them for the M2TS
    # The subtitles will be handled separately by tsMuxeR if available
    # For now, just include PGS subs if they exist (can be copied)
    pgs_count = 0
    for i, sub in enumerate(subtitle_streams):
        codec = sub.get("codec_name", "").lower()
        if codec in ["hdmv_pgs_subtitle", "pgs"]:
            cmd.extend(["-map", f"0:s:{i}"])
            pgs_count += 1

    if pgs_count > 0:
        cmd.extend(["-c:s", "copy"])
        logger.info(f"Including {pgs_count} PGS subtitle tracks")
    elif subtitle_streams:
        logger.info(f"Note: {len(subtitle_streams)} DVD subtitle tracks will be handled separately")
        logger.info("  (ffmpeg cannot encode PGS subtitles - use tsMuxeR for subtitle conversion)")

    # Output as M2TS (Blu-ray transport stream)
    cmd.extend([
        "-f", "mpegts",
        str(output_file),
    ])

    logger.info("Encoding to UHD Blu-ray compatible format...")
    logger.info(f"Video: HEVC Main 10 @ {video_bitrate} (native {width}x{height})")
    logger.info(f"Audio: {'copy' if audio_streams and audio_streams[0].get('codec_name', '').lower() in ['ac3', 'eac3', 'dts', 'truehd'] else 'AC3'} @ {audio_bitrate}")

    # Run encoding with progress
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    # Show progress and capture output for error reporting
    output_lines = []
    for line in process.stdout:
        output_lines.append(line)
        if "frame=" in line or "time=" in line:
            print(f"\r{line.strip()[:80]}", end="", flush=True)

    process.wait()
    print()  # Newline after progress

    if process.returncode != 0:
        logger.error("Encoding failed")
        # Show last 20 lines of output to help debug
        error_output = "".join(output_lines[-20:])
        logger.error(f"ffmpeg output:\n{error_output}")
        return False

    if output_file.exists():
        size_gb = output_file.stat().st_size / (1024 ** 3)
        logger.info(f"Created: {output_file} ({size_gb:.2f} GB)")
        return True

    return False


def create_bluray_structure(
    m2ts_file: Path,
    output_dir: Path,
    title: str = "Movie",
) -> Path:
    """Create Blu-ray disc structure (BDMV folder).

    This creates the folder structure that can be burned to BD-R.
    For full authoring with menus, use tsMuxeR or commercial software.

    Args:
        m2ts_file: Input M2TS file
        output_dir: Output directory for BDMV structure
        title: Movie title

    Returns:
        Path to BDMV directory
    """
    # tsMuxeR can create proper BD structure
    tsmuxer = shutil.which("tsMuxeR")

    if tsmuxer:
        return _create_bdmv_with_tsmuxer(m2ts_file, output_dir, title, tsmuxer)
    else:
        logger.warning("tsMuxeR not found - creating simple BD structure")
        return _create_simple_bdmv(m2ts_file, output_dir)


def _create_bdmv_with_tsmuxer(
    m2ts_file: Path,
    output_dir: Path,
    title: str,
    tsmuxer: str,
) -> Path:
    """Create BDMV structure using tsMuxeR."""
    bdmv_dir = output_dir / "BDMV"

    # Create tsMuxeR meta file
    meta_file = output_dir / "tsmuxer.meta"
    meta_content = f"""MUXOPT --no-pcr-on-video-pid --new-audio-pes --blu-ray --hdmv-descriptors --blu-ray-v3 --label="{title}"
V_MPEG4/ISO/AVC, "{m2ts_file}", fps=23.976, level=4.1, insertSEI, contSPS
"""

    # Get audio/subtitle info from the file
    info = get_video_info(m2ts_file)
    for stream in info.get("streams", []):
        if stream["codec_type"] == "audio":
            meta_content += f'A_AC3, "{m2ts_file}", lang=eng\n'
            break

    meta_file.write_text(meta_content)

    cmd = [tsmuxer, str(meta_file), str(output_dir)]

    logger.info("Creating Blu-ray structure with tsMuxeR...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"tsMuxeR failed: {result.stderr}")
        return None

    return bdmv_dir


def _create_simple_bdmv(m2ts_file: Path, output_dir: Path) -> Path:
    """Create minimal BD structure manually."""
    bdmv_dir = output_dir / "BDMV"
    stream_dir = bdmv_dir / "STREAM"

    stream_dir.mkdir(parents=True, exist_ok=True)

    # Copy M2TS file to STREAM directory with proper naming
    dest = stream_dir / "00000.m2ts"
    shutil.copy2(m2ts_file, dest)

    logger.info(f"Created simple BDMV structure at {bdmv_dir}")
    logger.info("Note: For full BD authoring with menus, install tsMuxeR")

    return bdmv_dir


def burn_to_disc(bdmv_dir: Path, drive: str = None) -> bool:
    """Burn BDMV structure to Blu-ray disc.

    Uses ImgBurn (Windows) or growisofs (Linux).
    """
    # Check for ImgBurn on Windows
    imgburn = shutil.which("ImgBurn")
    if not imgburn:
        imgburn_paths = [
            Path(r"C:\Program Files\ImgBurn\ImgBurn.exe"),
            Path(r"C:\Program Files (x86)\ImgBurn\ImgBurn.exe"),
        ]
        for p in imgburn_paths:
            if p.exists():
                imgburn = str(p)
                break

    if imgburn:
        # Use ImgBurn to burn
        cmd = [
            imgburn,
            "/MODE", "BUILD",
            "/BUILDMODE", "IMAGEFILE",
            "/SRC", str(bdmv_dir.parent),  # Parent contains BDMV folder
            "/DEST", str(bdmv_dir.parent / "bluray.iso"),
            "/FILESYSTEM", "UDF",
            "/UDFREVISION", "2.50",
            "/START",
            "/CLOSE",
        ]

        logger.info("Creating ISO with ImgBurn...")
        result = subprocess.run(cmd)

        if result.returncode == 0:
            logger.info(f"Created ISO: {bdmv_dir.parent / 'bluray.iso'}")
            logger.info("Use ImgBurn to burn the ISO to a BD-R disc")
            return True

    # Check for mkisofs/genisoimage
    mkisofs = shutil.which("mkisofs") or shutil.which("genisoimage")
    if mkisofs:
        iso_file = bdmv_dir.parent / "bluray.iso"
        cmd = [
            mkisofs,
            "-o", str(iso_file),
            "-udf",
            "-V", "BLURAY",
            str(bdmv_dir.parent),
        ]

        logger.info("Creating ISO with mkisofs...")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            logger.info(f"Created ISO: {iso_file}")
            return True

    logger.warning("No burning software found")
    logger.info("Install ImgBurn to create/burn Blu-ray discs")
    logger.info(f"BDMV structure created at: {bdmv_dir}")
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Convert MKV to Blu-ray and optionally burn to disc"
    )
    parser.add_argument("input", type=Path, help="Input MKV file")
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output directory (default: same as input)"
    )
    parser.add_argument(
        "--title", "-t", type=str, default=None,
        help="Movie title for disc label"
    )
    parser.add_argument(
        "--bitrate", "-b", type=str, default="50M",
        help="Video bitrate (default: 50M for high quality UHD)"
    )
    parser.add_argument(
        "--burn", action="store_true",
        help="Burn to disc after creating structure"
    )
    parser.add_argument(
        "--iso-only", action="store_true",
        help="Only create ISO, don't burn"
    )
    parser.add_argument(
        "--keep-m2ts", action="store_true",
        help="Keep intermediate M2TS file"
    )

    args = parser.parse_args()

    if not args.input.exists():
        logger.error(f"Input file not found: {args.input}")
        return 1

    # Setup paths
    output_dir = args.output or args.input.parent / "bluray_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    title = args.title or args.input.stem
    m2ts_file = output_dir / f"{title}.m2ts"

    # Step 1: Convert to BD-compatible format
    logger.info("=" * 60)
    logger.info(f"Converting to Blu-ray format: {args.input.name}")
    logger.info("=" * 60)

    if not create_bluray_compatible_video(args.input, m2ts_file, args.bitrate):
        logger.error("Failed to create Blu-ray compatible video")
        return 1

    # Step 2: Create BDMV structure
    logger.info("=" * 60)
    logger.info("Creating Blu-ray disc structure")
    logger.info("=" * 60)

    bdmv_dir = create_bluray_structure(m2ts_file, output_dir, title)
    if not bdmv_dir:
        logger.error("Failed to create BDMV structure")
        return 1

    # Cleanup intermediate file
    if not args.keep_m2ts and m2ts_file.exists():
        m2ts_file.unlink()

    # Step 3: Burn or create ISO
    if args.burn or args.iso_only:
        logger.info("=" * 60)
        logger.info("Creating Blu-ray ISO")
        logger.info("=" * 60)
        burn_to_disc(bdmv_dir)

    logger.info("=" * 60)
    logger.info(f"Complete! Blu-ray structure: {bdmv_dir}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
