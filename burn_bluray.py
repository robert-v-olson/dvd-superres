"""Burn upscaled MKV to standard Blu-ray disc.

Creates a Blu-ray compatible structure from an MKV file and optionally burns it.

Standard Blu-ray spec (BD-ROM):
- Video: H.264 (AVC) High Profile Level 4.1, up to 40 Mbps
- Audio: AC3 (Dolby Digital), DTS, LPCM, TrueHD, DTS-HD MA
- Subtitles: PGS (Presentation Graphics Stream)
- Resolution: Up to 1920x1080
- Frame rates: 23.976, 24, 25, 29.97, 50, 59.94 fps

For 1080p upscaled DVDs, this creates discs playable on ANY Blu-ray player.

Usage:
    python burn_bluray.py input.mkv [--output OUTPUT_DIR] [--burn] [--title "Movie Title"]
"""

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def normalize_path(path_str: str) -> Path:
    """Normalize path from various formats (MSYS, Windows, Unix).

    Handles:
    - /e/path/to/file -> E:/path/to/file (MSYS/Git Bash)
    - E:/path/to/file -> E:/path/to/file (Windows)
    - /path/to/file -> /path/to/file (Unix, unchanged)
    """
    # Handle MSYS/Git Bash style paths: /e/... -> E:/...
    msys_match = re.match(r'^/([a-zA-Z])(/.*)?$', path_str)
    if msys_match:
        drive = msys_match.group(1).upper()
        rest = msys_match.group(2) or ''
        return Path(f"{drive}:{rest}")
    return Path(path_str)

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


def get_frame_rate(input_file: Path) -> str:
    """Get frame rate as fraction string."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "csv=p=0",
        str(input_file),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Clean up output - take first line, strip whitespace and trailing commas
    fps_str = result.stdout.strip().split('\n')[0].strip().rstrip(",")
    # Validate it looks like a frame rate (number or fraction)
    if fps_str and ('/' in fps_str or fps_str.replace('.', '').isdigit()):
        return fps_str
    return "24000/1001"  # Default to 23.976


def create_bluray_compatible_video(
    input_file: Path,
    output_file: Path,
    video_bitrate: str = "15M",
    audio_bitrate: str = "448k",
) -> bool:
    """Convert MKV to standard Blu-ray compatible format.

    Standard Blu-ray spec:
    - Video: H.264 High Profile Level 4.1, up to 40 Mbps
    - Audio: AC3 at 448-640 kbps (5.1) or 192-256 kbps (stereo)
    - Container: M2TS (MPEG-2 Transport Stream)
    - Resolution: Up to 1920x1080

    Args:
        input_file: Source MKV file
        output_file: Output M2TS file
        video_bitrate: Target video bitrate (default 30M, max 40M for BD)
        audio_bitrate: Target audio bitrate for AC3

    Returns:
        True if successful
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    # Get input info
    info = get_video_info(input_file)
    fps_str = get_frame_rate(input_file)

    # Parse frame rate for BD compliance check
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / float(den)
    else:
        fps = float(fps_str)

    # BD-legal frame rates: 23.976, 24, 25, 29.97, 50, 59.94
    bd_legal_fps = [23.976, 24.0, 25.0, 29.97, 50.0, 59.94]
    fps_ok = any(abs(fps - legal) < 0.01 for legal in bd_legal_fps)
    if not fps_ok:
        logger.warning(f"Frame rate {fps:.3f} may not be BD-compliant")
        logger.warning("Standard BD rates: 23.976, 24, 25, 29.97, 50, 59.94")

    # Find streams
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

    logger.info(f"Input video: {width}x{height} @ {fps:.3f} fps")
    logger.info(f"Audio tracks: {len(audio_streams)}")
    logger.info(f"Subtitle tracks: {len(subtitle_streams)}")

    # Check resolution - BD max is 1920x1080
    if width > 1920 or height > 1080:
        logger.warning(f"Resolution {width}x{height} exceeds BD spec (1920x1080)")
        logger.warning("Video will be scaled down to fit")
        scale_filter = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2"
    else:
        # Ensure even dimensions
        scale_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2"

    # Build ffmpeg command
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-i", str(input_file),
    ]

    # Video encoding - H.264 High Profile Level 4.1 for standard BD
    cmd.extend([
        "-map", "0:v:0",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.1",  # BD requirement
        "-b:v", video_bitrate,
        "-maxrate", "40M",  # BD max
        "-bufsize", "30M",
        "-preset", "slow",  # Better quality
        "-pix_fmt", "yuv420p",  # 8-bit for standard BD
        "-x264-params", "nal-hrd=vbr:aud=1:slices=4",  # BD compliance
        "-vf", scale_filter,
        # Color space for HD content
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
    ])

    # Audio - convert to AC3 for maximum compatibility
    for i, audio in enumerate(audio_streams):
        cmd.extend(["-map", f"0:a:{i}"])

    if audio_streams:
        first_audio_codec = audio_streams[0].get("codec_name", "").lower()
        channels = int(audio_streams[0].get("channels", 2))

        # Check if audio is already BD-compatible
        if first_audio_codec in ["ac3", "eac3", "dts", "truehd", "pcm_s16le", "pcm_s24le"]:
            cmd.extend(["-c:a", "copy"])
            logger.info(f"Keeping original audio: {first_audio_codec}")
        else:
            # Convert to AC3 - adjust bitrate based on channels
            if channels >= 6:
                ac3_bitrate = "640k"  # 5.1 surround
            else:
                ac3_bitrate = "256k"  # Stereo
            cmd.extend([
                "-c:a", "ac3",
                "-b:a", ac3_bitrate,
                "-ar", "48000",  # BD requires 48kHz
            ])
            logger.info(f"Converting audio to AC3 @ {ac3_bitrate}")

    # Subtitles - BD requires PGS format
    # ffmpeg can copy PGS but cannot encode to PGS
    pgs_count = 0
    for i, sub in enumerate(subtitle_streams):
        codec = sub.get("codec_name", "").lower()
        if codec in ["hdmv_pgs_subtitle", "pgs"]:
            cmd.extend(["-map", f"0:s:{i}"])
            pgs_count += 1

    if pgs_count > 0:
        cmd.extend(["-c:s", "copy"])
        logger.info(f"Including {pgs_count} PGS subtitle tracks in video stream")
    elif subtitle_streams:
        logger.info(f"Note: {len(subtitle_streams)} text subtitle tracks will be converted separately by tsMuxeR")

    # Output as M2TS (Blu-ray transport stream)
    cmd.extend([
        "-f", "mpegts",
        "-mpegts_m2ts_mode", "1",  # M2TS mode for BD
        str(output_file),
    ])

    logger.info("=" * 50)
    logger.info("Encoding to Blu-ray compatible format...")
    logger.info(f"Video: H.264 High@4.1 @ {video_bitrate}")
    logger.info(f"Output: {output_file}")
    logger.info("=" * 50)

    # Run encoding with progress
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    output_lines = []
    for line in process.stdout:
        output_lines.append(line)
        if "frame=" in line or "time=" in line:
            print(f"\r{line.strip()[:80]}", end="", flush=True)

    process.wait()
    print()

    if process.returncode != 0:
        logger.error("Encoding failed")
        error_output = "".join(output_lines[-20:])
        logger.error(f"ffmpeg output:\n{error_output}")
        return False

    if output_file.exists():
        size_gb = output_file.stat().st_size / (1024 ** 3)
        logger.info(f"Created: {output_file} ({size_gb:.2f} GB)")
        return True

    return False


def find_external_subtitles(video_file: Path) -> list[tuple[Path, str, str]]:
    """Find external subtitle files next to a video file.

    Looks for .srt, .ass, .ssa files with same base name or containing video name.
    Examples: movie.srt, movie.en.srt, movie.eng.srt, movie_English.srt

    Args:
        video_file: Path to video file

    Returns:
        List of (srt_path, language, title) tuples
    """
    subtitle_files = []
    video_stem = video_file.stem
    video_dir = video_file.parent

    # Common subtitle extensions
    sub_extensions = ['.srt', '.ass', '.ssa', '.sub']

    # Language code patterns
    lang_codes = {
        'en': 'eng', 'eng': 'eng', 'english': 'eng',
        'es': 'spa', 'spa': 'spa', 'spanish': 'spa',
        'fr': 'fra', 'fra': 'fra', 'french': 'fra',
        'de': 'deu', 'deu': 'deu', 'german': 'deu',
        'it': 'ita', 'ita': 'ita', 'italian': 'ita',
        'pt': 'por', 'por': 'por', 'portuguese': 'por',
        'ru': 'rus', 'rus': 'rus', 'russian': 'rus',
        'ja': 'jpn', 'jpn': 'jpn', 'japanese': 'jpn',
        'zh': 'zho', 'zho': 'zho', 'chinese': 'zho',
        'ko': 'kor', 'kor': 'kor', 'korean': 'kor',
    }

    for sub_file in video_dir.iterdir():
        if not sub_file.is_file():
            continue
        if sub_file.suffix.lower() not in sub_extensions:
            continue

        # Check if subtitle matches video file
        sub_stem = sub_file.stem.lower()
        video_stem_lower = video_stem.lower()

        # Must start with video name or be very similar
        if not (sub_stem.startswith(video_stem_lower) or
                video_stem_lower.startswith(sub_stem.split('.')[0])):
            continue

        # Try to extract language from filename
        # e.g., movie.en.srt, movie.eng.srt, movie_English.srt
        lang = 'eng'  # Default
        title = ''
        remaining = sub_stem[len(video_stem_lower):].strip('._- ').lower()

        for code, iso in lang_codes.items():
            if remaining == code or remaining.startswith(code + '.') or remaining.startswith(code + '_'):
                lang = iso
                break

        subtitle_files.append((sub_file, lang, title))
        logger.info(f"Found external subtitle: {sub_file.name} ({lang})")

    return subtitle_files


def extract_subtitles(input_file: Path, output_dir: Path) -> list[tuple[Path, str, str]]:
    """Extract SRT subtitles from MKV file and find external subtitle files.

    Args:
        input_file: Source MKV file
        output_dir: Directory to save extracted subtitles

    Returns:
        List of (srt_path, language, title) tuples
    """
    subtitle_files = []

    # First, check for external subtitle files
    external_subs = find_external_subtitles(input_file)
    subtitle_files.extend(external_subs)

    # Then extract embedded subtitles
    info = get_video_info(input_file)

    for stream in info.get("streams", []):
        if stream.get("codec_type") == "subtitle":
            codec = stream.get("codec_name", "").lower()
            index = stream.get("index", 0)

            # Only extract text-based subtitles that tsMuxeR can convert
            if codec in ["subrip", "srt", "ass", "ssa"]:
                # Get language tag if available
                tags = stream.get("tags", {})
                lang = tags.get("language", "eng")
                title_tag = tags.get("title", "")

                output_ext = "srt" if codec in ["subrip", "srt"] else codec
                srt_file = output_dir / f"subtitle_{index}_{lang}.{output_ext}"

                cmd = [
                    "ffmpeg", "-y", "-hide_banner",
                    "-i", str(input_file),
                    "-map", f"0:{index}",
                    "-c:s", "srt" if codec in ["subrip", "srt"] else "copy",
                    str(srt_file),
                ]

                logger.info(f"Extracting subtitle track {index} ({lang}) -> {srt_file.name}")
                result = subprocess.run(cmd, capture_output=True, text=True)

                if result.returncode == 0 and srt_file.exists():
                    subtitle_files.append((srt_file, lang, title_tag))
                else:
                    logger.warning(f"Failed to extract subtitle track {index}")

    return subtitle_files


def create_bluray_structure(
    m2ts_file: Path,
    output_dir: Path,
    title: str = "Movie",
    subtitle_files: list = None,
) -> Path:
    """Create Blu-ray disc structure (BDMV folder).

    Uses tsMuxeR if available (recommended), otherwise creates minimal structure.

    Args:
        m2ts_file: Input M2TS file
        output_dir: Output directory for BDMV structure
        title: Movie title
        subtitle_files: List of (srt_path, language, title) tuples

    Returns:
        Path to BDMV directory
    """
    tsmuxer = shutil.which("tsMuxeR") or shutil.which("tsmuxer")

    # Check common install locations on Windows
    if not tsmuxer:
        for path in [
            Path(r"C:\Program Files\tsMuxeR\tsMuxeR.exe"),
            Path(r"C:\Program Files (x86)\tsMuxeR\tsMuxeR.exe"),
        ]:
            if path.exists():
                tsmuxer = str(path)
                break

    if tsmuxer:
        return _create_bdmv_with_tsmuxer(m2ts_file, output_dir, title, tsmuxer, subtitle_files or [])
    else:
        logger.warning("tsMuxeR not found - creating simple BD structure")
        logger.info("For best results, install tsMuxeR from: https://github.com/justdan96/tsMuxer")
        return _create_simple_bdmv(m2ts_file, output_dir)


def _create_bdmv_with_tsmuxer(
    m2ts_file: Path,
    output_dir: Path,
    title: str,
    tsmuxer: str,
    subtitle_files: list = None,
) -> Path:
    """Create BDMV structure using tsMuxeR."""
    bdmv_output = output_dir / "BD"

    # Get video info for meta file
    info = get_video_info(m2ts_file)
    fps_str = get_frame_rate(m2ts_file)

    # Parse fps for tsMuxeR format
    if "/" in fps_str:
        # Handle cases like "24000/1001" but also edge cases with extra slashes
        parts = fps_str.split("/")
        num, den = parts[0], parts[1]
        fps = float(num) / float(den)
    else:
        fps = float(fps_str)

    # Map to tsMuxeR fps values
    if abs(fps - 23.976) < 0.01:
        tsmuxer_fps = "23.976"
    elif abs(fps - 29.97) < 0.01:
        tsmuxer_fps = "29.97"
    elif abs(fps - 25.0) < 0.01:
        tsmuxer_fps = "25"
    elif abs(fps - 24.0) < 0.01:
        tsmuxer_fps = "24"
    else:
        tsmuxer_fps = "29.97"  # Default to NTSC

    # Create tsMuxeR meta file
    meta_file = output_dir / "tsmuxer.meta"
    meta_lines = [
        f'MUXOPT --no-pcr-on-video-pid --new-audio-pes --blu-ray --hdmv-descriptors --label="{title}"',
    ]

    # For M2TS files, we need to specify track PIDs
    # Get stream PIDs from ffprobe (id field contains PID as hex like "0x1011")
    video_pid = None
    audio_pid = None
    audio_codec = None
    for stream in info.get("streams", []):
        stream_id = stream.get("id", "")
        # Convert hex PID to decimal (e.g., "0x1011" -> 4113)
        if stream_id.startswith("0x"):
            pid = int(stream_id, 16)
        else:
            pid = stream.get("index", 0) + 1  # Fallback to 1-based index

        if stream["codec_type"] == "video" and video_pid is None:
            video_pid = pid
        elif stream["codec_type"] == "audio" and audio_pid is None:
            audio_pid = pid
            audio_codec = stream.get("codec_name", "").lower()

    # Add video track with track parameter (PID) for M2TS
    meta_lines.append(
        f'V_MPEG4/ISO/AVC, "{m2ts_file}", track={video_pid if video_pid else 4113}, fps={tsmuxer_fps}, insertSEI, contSPS, level=4.1'
    )

    # Add audio track
    if audio_pid and audio_codec:
        if audio_codec in ["ac3", "eac3"]:
            meta_lines.append(f'A_AC3, "{m2ts_file}", track={audio_pid}, lang=eng')
        elif audio_codec == "dts":
            meta_lines.append(f'A_DTS, "{m2ts_file}", track={audio_pid}, lang=eng')
        elif "pcm" in audio_codec:
            meta_lines.append(f'A_LPCM, "{m2ts_file}", track={audio_pid}, lang=eng')
        else:
            # Default to AC3
            meta_lines.append(f'A_AC3, "{m2ts_file}", track={audio_pid}, lang=eng')

    # Add subtitle tracks - tsMuxeR will convert SRT to PGS
    if subtitle_files:
        for srt_file, lang, sub_title in subtitle_files:
            # tsMuxeR uses S_TEXT/UTF8 for SRT files and converts to PGS
            # video-width and video-height help with subtitle positioning
            # fps must match video for proper timing
            meta_lines.append(
                f'S_TEXT/UTF8, "{srt_file}", font-name="Arial", font-size=65, font-color=0xffffffff, bottom-offset=24, font-border=2, text-align=center, video-width=1920, video-height=1080, fps={tsmuxer_fps}, lang={lang}'
            )
            logger.info(f"Adding subtitle: {srt_file.name} ({lang})")

    meta_content = "\n".join(meta_lines)
    meta_file.write_text(meta_content)

    logger.info(f"tsMuxeR meta file:\n{meta_content}")

    # Run tsMuxeR
    cmd = [tsmuxer, str(meta_file), str(bdmv_output)]

    logger.info("Creating Blu-ray structure with tsMuxeR...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"tsMuxeR failed: {result.stderr}")
        logger.error(f"stdout: {result.stdout}")
        return None

    # Cleanup meta file
    meta_file.unlink()

    bdmv_dir = bdmv_output / "BDMV"
    if bdmv_dir.exists():
        logger.info(f"Created BDMV structure at {bdmv_dir}")
        return bdmv_dir

    return bdmv_output


def _create_simple_bdmv(m2ts_file: Path, output_dir: Path) -> Path:
    """Create minimal BD structure manually.

    Note: This simple structure may not work on all players.
    For best compatibility, use tsMuxeR.
    """
    bd_dir = output_dir / "BD"
    bdmv_dir = bd_dir / "BDMV"
    stream_dir = bdmv_dir / "STREAM"
    playlist_dir = bdmv_dir / "PLAYLIST"
    clipinf_dir = bdmv_dir / "CLIPINF"
    backup_dir = bdmv_dir / "BACKUP"

    # Create directory structure
    for d in [stream_dir, playlist_dir, clipinf_dir, backup_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Copy M2TS file to STREAM directory
    dest = stream_dir / "00000.m2ts"
    logger.info(f"Copying {m2ts_file.name} to {dest}")
    shutil.copy2(m2ts_file, dest)

    logger.info(f"Created simple BDMV structure at {bdmv_dir}")
    logger.warning("Note: This minimal structure may not work on all players")
    logger.warning("For full compatibility, install tsMuxeR")

    return bdmv_dir


def create_iso(bdmv_parent: Path, output_iso: Path) -> bool:
    """Create ISO image from BDMV structure."""

    # Try ImgBurn on Windows
    imgburn = shutil.which("ImgBurn")
    if not imgburn:
        for path in [
            Path(r"C:\Program Files\ImgBurn\ImgBurn.exe"),
            Path(r"C:\Program Files (x86)\ImgBurn\ImgBurn.exe"),
        ]:
            if path.exists():
                imgburn = str(path)
                break

    if imgburn:
        cmd = [
            imgburn,
            "/MODE", "BUILD",
            "/BUILDMODE", "IMAGEFILE",
            "/SRC", str(bdmv_parent),
            "/DEST", str(output_iso),
            "/FILESYSTEM", "UDF",
            "/UDFREVISION", "2.50",  # BD uses UDF 2.50
            "/START",
            "/CLOSE",
        ]

        logger.info("Creating ISO with ImgBurn...")
        result = subprocess.run(cmd)
        return result.returncode == 0

    # Try mkisofs/genisoimage
    mkisofs = shutil.which("mkisofs") or shutil.which("genisoimage")
    if mkisofs:
        cmd = [
            mkisofs,
            "-o", str(output_iso),
            "-udf",
            "-allow-limited-size",
            "-V", "BLURAY",
            "-volset", "BLURAY",
            str(bdmv_parent),
        ]

        logger.info("Creating ISO with mkisofs...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"mkisofs failed: {result.stderr}")
        return result.returncode == 0

    logger.warning("No ISO creation tool found")
    logger.info("Install ImgBurn (Windows) or mkisofs (Linux) to create ISO")
    return False


def process_single_file(
    input_file: Path,
    output_dir: Path = None,
    title: str = None,
    bitrate: str = "20M",
    create_iso_file: bool = False,
    keep_m2ts: bool = False,
    skip_encode: bool = False,
    no_subs: bool = False,
) -> bool:
    """Process a single video file to Blu-ray format.

    Returns:
        True if successful, False otherwise
    """
    # Setup paths
    output_dir = output_dir or input_file.parent / "bluray_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    title = title or input_file.stem
    m2ts_file = output_dir / f"{title}.m2ts"

    # Step 1: Convert to BD-compatible format
    if skip_encode and m2ts_file.exists():
        size_gb = m2ts_file.stat().st_size / (1024 ** 3)
        logger.info("=" * 60)
        logger.info(f"Skipping encode - M2TS already exists: {m2ts_file.name} ({size_gb:.2f} GB)")
        logger.info("=" * 60)
    else:
        logger.info("=" * 60)
        logger.info(f"Converting to Blu-ray format: {input_file.name}")
        logger.info("Target: Standard Blu-ray (H.264 High@4.1, 1080p)")
        logger.info("=" * 60)

        if not create_bluray_compatible_video(input_file, m2ts_file, bitrate):
            logger.error("Failed to create Blu-ray compatible video")
            return False

    # Step 2: Extract subtitles from source if needed
    subtitle_files = []
    if not no_subs:
        logger.info("=" * 60)
        logger.info("Extracting subtitles from source")
        logger.info("=" * 60)
        subtitle_files = extract_subtitles(input_file, output_dir)
        if subtitle_files:
            logger.info(f"Found {len(subtitle_files)} subtitle track(s)")
        else:
            logger.info("No compatible subtitle tracks found")

    # Step 3: Create BDMV structure
    logger.info("=" * 60)
    logger.info("Creating Blu-ray disc structure")
    logger.info("=" * 60)

    bdmv_dir = create_bluray_structure(m2ts_file, output_dir, title, subtitle_files)
    if not bdmv_dir:
        logger.error("Failed to create BDMV structure")
        return False

    # Get parent of BDMV for ISO creation
    bdmv_parent = bdmv_dir.parent

    # Cleanup intermediate M2TS file (it's copied into BDMV/STREAM)
    if not keep_m2ts and m2ts_file.exists():
        m2ts_file.unlink()
        logger.info("Cleaned up intermediate M2TS file")

    # Step 4: Create ISO if requested
    if create_iso_file:
        logger.info("=" * 60)
        logger.info("Creating Blu-ray ISO image")
        logger.info("=" * 60)

        iso_file = output_dir / f"{title}.iso"
        if create_iso(bdmv_parent, iso_file):
            logger.info(f"Created ISO: {iso_file}")
        else:
            logger.warning("ISO creation failed - BDMV structure is still available")

    # Done
    logger.info("=" * 60)
    logger.info("Complete!")
    logger.info(f"Blu-ray structure: {bdmv_parent}")
    logger.info("")
    logger.info("To burn to disc:")
    logger.info("  1. Use ImgBurn to burn the BD folder to a BD-R disc")
    logger.info("  2. Or create an ISO first with --iso flag")
    logger.info("")
    logger.info("This disc will play on ANY standard Blu-ray player.")
    logger.info("=" * 60)

    return True


def find_video_files(directory: Path) -> list[Path]:
    """Find all video files (mkv, mp4) in directory and subdirectories."""
    video_extensions = {'.mkv', '.mp4', '.MKV', '.MP4'}
    video_files = []

    for path in directory.rglob('*'):
        if path.is_file() and path.suffix in video_extensions:
            video_files.append(path)

    return sorted(video_files)


def find_video_files_in_dir(directory: Path) -> list[Path]:
    """Find video files directly in a directory (not recursive)."""
    video_extensions = {'.mkv', '.mp4', '.MKV', '.MP4'}
    video_files = []

    for path in directory.iterdir():
        if path.is_file() and path.suffix in video_extensions:
            video_files.append(path)

    return sorted(video_files)


def is_already_processed(video_file: Path) -> bool:
    """Check if a video file has already been processed to Blu-ray."""
    output_dir = video_file.parent / "bluray_output"

    # Check if BDMV structure exists
    bdmv_dir = output_dir / "BD" / "BDMV"
    if bdmv_dir.exists():
        # Check if it has the expected structure
        stream_dir = bdmv_dir / "STREAM"
        if stream_dir.exists() and any(stream_dir.glob("*.m2ts")):
            return True

    return False


def is_tv_show_directory(directory: Path) -> bool:
    """Check if a directory contains multiple video files (TV show).

    A directory is considered a TV show if it has 2+ video files directly in it.
    """
    video_files = find_video_files_in_dir(directory)
    return len(video_files) >= 2


def get_video_duration(video_file: Path) -> float:
    """Get video duration in seconds."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(video_file),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except (ValueError, TypeError):
        return 0.0


def process_tv_show(
    video_files: list[Path],
    output_dir: Path,
    title: str,
    bitrate: str = "20M",
    create_iso_file: bool = False,
    keep_m2ts: bool = False,
    skip_encode: bool = False,
    no_subs: bool = False,
) -> bool:
    """Process multiple video files as a TV show disc with chapters.

    Each episode becomes a chapter on the disc, allowing navigation.

    Args:
        video_files: List of video files (episodes) sorted by name
        output_dir: Output directory for Blu-ray structure
        title: Show/disc title
        bitrate: Video encoding bitrate
        create_iso_file: Whether to create ISO
        keep_m2ts: Keep intermediate files
        skip_encode: Skip encoding if M2TS exists
        no_subs: Don't include subtitles

    Returns:
        True if successful
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"Processing TV Show: {title}")
    logger.info(f"Episodes: {len(video_files)}")
    logger.info("=" * 60)

    # Step 1: Encode each episode to M2TS
    m2ts_files = []
    chapter_times = []  # Track chapter start times
    current_time = 0.0

    for i, video_file in enumerate(video_files, 1):
        episode_name = video_file.stem
        m2ts_file = output_dir / f"{episode_name}.m2ts"

        logger.info("")
        logger.info(f"[Episode {i}/{len(video_files)}] {episode_name}")

        if skip_encode and m2ts_file.exists():
            size_gb = m2ts_file.stat().st_size / (1024 ** 3)
            logger.info(f"  Skipping encode - exists ({size_gb:.2f} GB)")
        else:
            logger.info(f"  Encoding to H.264...")
            if not create_bluray_compatible_video(video_file, m2ts_file, bitrate):
                logger.error(f"  Failed to encode {episode_name}")
                return False

        m2ts_files.append(m2ts_file)

        # Track chapter time
        chapter_times.append(current_time)
        duration = get_video_duration(m2ts_file)
        current_time += duration
        logger.info(f"  Chapter {i} at {chapter_times[-1]:.1f}s, duration {duration:.1f}s")

    # Step 2: Collect all subtitles
    all_subtitle_files = []
    if not no_subs:
        logger.info("")
        logger.info("=" * 60)
        logger.info("Collecting subtitles from all episodes")
        logger.info("=" * 60)

        for i, video_file in enumerate(video_files):
            episode_subs = extract_subtitles(video_file, output_dir)
            # Rename to include episode number to avoid conflicts
            for sub_file, lang, sub_title in episode_subs:
                # For TV shows, we'll include all subs but they need to be merged
                # Actually tsMuxeR doesn't support multiple subtitle files easily
                # For now, just use first episode's subs or skip
                pass

        # For simplicity, just use first episode's subtitles if available
        if video_files:
            all_subtitle_files = extract_subtitles(video_files[0], output_dir)
            if all_subtitle_files:
                logger.info(f"Using subtitles from first episode")

    # Step 3: Create BDMV structure with all episodes
    logger.info("")
    logger.info("=" * 60)
    logger.info("Creating Blu-ray disc structure with chapters")
    logger.info("=" * 60)

    bdmv_dir = create_tv_show_bluray_structure(
        m2ts_files, output_dir, title, chapter_times, all_subtitle_files
    )

    if not bdmv_dir:
        logger.error("Failed to create BDMV structure")
        return False

    bdmv_parent = bdmv_dir.parent

    # Cleanup intermediate M2TS files
    if not keep_m2ts:
        for m2ts_file in m2ts_files:
            if m2ts_file.exists():
                m2ts_file.unlink()
        logger.info("Cleaned up intermediate M2TS files")

    # Step 4: Create ISO if requested
    if create_iso_file:
        logger.info("=" * 60)
        logger.info("Creating Blu-ray ISO image")
        logger.info("=" * 60)

        iso_file = output_dir / f"{title}.iso"
        if create_iso(bdmv_parent, iso_file):
            logger.info(f"Created ISO: {iso_file}")
        else:
            logger.warning("ISO creation failed - BDMV structure is still available")

    # Done
    logger.info("=" * 60)
    logger.info("Complete!")
    logger.info(f"Blu-ray structure: {bdmv_parent}")
    logger.info(f"Episodes: {len(video_files)} (each as a chapter)")
    logger.info("")
    logger.info("Navigation: Use chapter skip on your Blu-ray player to jump between episodes")
    logger.info("=" * 60)

    return True


def create_tv_show_bluray_structure(
    m2ts_files: list[Path],
    output_dir: Path,
    title: str,
    chapter_times: list[float],
    subtitle_files: list = None,
) -> Path:
    """Create Blu-ray structure for TV show with multiple M2TS files joined.

    tsMuxeR will concatenate the M2TS files and create chapter markers.
    """
    tsmuxer = shutil.which("tsMuxeR") or shutil.which("tsmuxer")

    if not tsmuxer:
        for path in [
            Path(r"C:\Program Files\tsMuxeR\tsMuxeR.exe"),
            Path(r"C:\Program Files (x86)\tsMuxeR\tsMuxeR.exe"),
        ]:
            if path.exists():
                tsmuxer = str(path)
                break

    if not tsmuxer:
        logger.error("tsMuxeR is required for TV show processing")
        return None

    bdmv_output = output_dir / "BD"

    # Get info from first M2TS file
    info = get_video_info(m2ts_files[0])
    fps_str = get_frame_rate(m2ts_files[0])

    if "/" in fps_str:
        parts = fps_str.split("/")
        fps = float(parts[0]) / float(parts[1])
    else:
        fps = float(fps_str)

    if abs(fps - 23.976) < 0.01:
        tsmuxer_fps = "23.976"
    elif abs(fps - 29.97) < 0.01:
        tsmuxer_fps = "29.97"
    elif abs(fps - 25.0) < 0.01:
        tsmuxer_fps = "25"
    elif abs(fps - 24.0) < 0.01:
        tsmuxer_fps = "24"
    else:
        tsmuxer_fps = "29.97"

    # Create tsMuxeR meta file
    meta_file = output_dir / "tsmuxer.meta"
    meta_lines = [
        f'MUXOPT --no-pcr-on-video-pid --new-audio-pes --blu-ray --hdmv-descriptors --label="{title}"',
    ]

    # Build file list for concatenation (tsMuxeR uses + to join files)
    # Format: "file1" + "file2" + "file3"
    video_files_str = ' + '.join(f'"{f}"' for f in m2ts_files)
    audio_files_str = video_files_str  # Same files for audio

    # Get PIDs from first file
    video_pid = None
    audio_pid = None
    audio_codec = None
    for stream in info.get("streams", []):
        stream_id = stream.get("id", "")
        if stream_id.startswith("0x"):
            pid = int(stream_id, 16)
        else:
            pid = stream.get("index", 0) + 1

        if stream["codec_type"] == "video" and video_pid is None:
            video_pid = pid
        elif stream["codec_type"] == "audio" and audio_pid is None:
            audio_pid = pid
            audio_codec = stream.get("codec_name", "").lower()

    # Add video track with all files
    meta_lines.append(
        f'V_MPEG4/ISO/AVC, {video_files_str}, track={video_pid if video_pid else 4113}, fps={tsmuxer_fps}, insertSEI, contSPS, level=4.1'
    )

    # Add audio track
    if audio_pid and audio_codec:
        if audio_codec in ["ac3", "eac3"]:
            meta_lines.append(f'A_AC3, {audio_files_str}, track={audio_pid}, lang=eng')
        elif audio_codec == "dts":
            meta_lines.append(f'A_DTS, {audio_files_str}, track={audio_pid}, lang=eng')
        elif "pcm" in audio_codec:
            meta_lines.append(f'A_LPCM, {audio_files_str}, track={audio_pid}, lang=eng')
        else:
            meta_lines.append(f'A_AC3, {audio_files_str}, track={audio_pid}, lang=eng')

    # Add subtitles if available
    if subtitle_files:
        for srt_file, lang, sub_title in subtitle_files:
            meta_lines.append(
                f'S_TEXT/UTF8, "{srt_file}", font-name="Arial", font-size=65, font-color=0xffffffff, bottom-offset=24, font-border=2, text-align=center, video-width=1920, video-height=1080, fps={tsmuxer_fps}, lang={lang}'
            )

    # Add chapter markers
    # tsMuxeR uses --custom-chapters option or chapters in the MUXOPT line
    # Format: chapters in seconds separated by semicolons
    if len(chapter_times) > 1:
        # Convert seconds to HH:MM:SS.mmm format
        chapter_strs = []
        for t in chapter_times:
            hours = int(t // 3600)
            mins = int((t % 3600) // 60)
            secs = t % 60
            chapter_strs.append(f"{hours:02d}:{mins:02d}:{secs:06.3f}")

        chapters_param = ';'.join(chapter_strs)
        # Modify MUXOPT to include chapters
        meta_lines[0] = f'MUXOPT --no-pcr-on-video-pid --new-audio-pes --blu-ray --hdmv-descriptors --custom-chapters="{chapters_param}" --label="{title}"'
        logger.info(f"Added {len(chapter_times)} chapter markers")

    meta_content = "\n".join(meta_lines)
    meta_file.write_text(meta_content)

    logger.info(f"tsMuxeR meta file:\n{meta_content}")

    # Run tsMuxeR
    cmd = [tsmuxer, str(meta_file), str(bdmv_output)]

    logger.info("Creating Blu-ray structure with tsMuxeR...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"tsMuxeR failed: {result.stderr}")
        logger.error(f"stdout: {result.stdout}")
        return None

    meta_file.unlink()

    bdmv_dir = bdmv_output / "BDMV"
    if bdmv_dir.exists():
        logger.info(f"Created BDMV structure at {bdmv_dir}")
        return bdmv_dir

    return bdmv_output


def main():
    parser = argparse.ArgumentParser(
        description="Convert MKV/MP4 to standard Blu-ray (H.264, 1080p, any player). "
                    "Can process a single file or all videos in a directory."
    )
    parser.add_argument("input", type=str, help="Input MKV/MP4 file or directory")
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output directory (default: bluray_output in same folder as input)"
    )
    parser.add_argument(
        "--title", "-t", type=str, default=None,
        help="Movie title for disc label (only for single file)"
    )
    parser.add_argument(
        "--bitrate", "-b", type=str, default="20M",
        help="Video bitrate (default: 20M, max 40M for BD)"
    )
    parser.add_argument(
        "--iso", action="store_true",
        help="Create ISO image after building structure"
    )
    parser.add_argument(
        "--keep-m2ts", action="store_true",
        help="Keep intermediate M2TS file"
    )
    parser.add_argument(
        "--skip-encode", action="store_true",
        help="Skip encoding if M2TS file already exists"
    )
    parser.add_argument(
        "--no-subs", action="store_true",
        help="Don't include subtitles"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Process files even if already processed"
    )
    parser.add_argument(
        "--tv-show", action="store_true",
        help="Force TV show mode (multiple episodes as chapters on one disc)"
    )
    parser.add_argument(
        "--no-tv-show", action="store_true",
        help="Force movie mode (each video as separate disc, no auto-detection)"
    )

    args = parser.parse_args()

    # Normalize input path (handles MSYS/Git Bash paths like /e/...)
    input_path = normalize_path(args.input)

    if not input_path.exists():
        logger.error(f"Input not found: {input_path}")
        return 1

    # Check if input is a directory
    if input_path.is_dir():
        logger.info("=" * 60)
        logger.info(f"Scanning directory: {input_path}")
        logger.info("=" * 60)

        # Check if this directory itself is a TV show (multiple videos in same dir)
        direct_videos = find_video_files_in_dir(input_path)

        # Determine if we should use TV show mode
        use_tv_mode = False
        if args.tv_show:
            use_tv_mode = True
        elif args.no_tv_show:
            use_tv_mode = False
        elif len(direct_videos) >= 2:
            # Auto-detect: 2+ videos in same directory = TV show
            use_tv_mode = True
            logger.info(f"Detected TV show mode ({len(direct_videos)} videos in directory)")

        if use_tv_mode and direct_videos:
            # Process as TV show - all videos become chapters on one disc
            if not args.force and is_already_processed(direct_videos[0]):
                logger.info("TV show already processed. Use --force to reprocess.")
                return 0

            output_dir = args.output or input_path / "bluray_output"
            title = args.title or input_path.name

            success = process_tv_show(
                video_files=direct_videos,
                output_dir=output_dir,
                title=title,
                bitrate="15M",
                create_iso_file=args.iso,
                keep_m2ts=args.keep_m2ts,
                skip_encode=args.skip_encode,
                no_subs=args.no_subs,
            )
            return 0 if success else 1

        # Otherwise, process all videos recursively as individual movies
        video_files = find_video_files(input_path)
        if not video_files:
            logger.error("No video files (mkv, mp4) found in directory")
            return 1

        logger.info(f"Found {len(video_files)} video file(s)")

        # Group videos by their parent directory to detect TV shows in subdirs
        from collections import defaultdict
        videos_by_dir = defaultdict(list)
        for vf in video_files:
            videos_by_dir[vf.parent].append(vf)

        # Process each directory
        success_count = 0
        fail_count = 0
        processed_dirs = set()

        for video_dir, dir_videos in videos_by_dir.items():
            if video_dir in processed_dirs:
                continue

            # Skip already processed unless --force
            if not args.force and is_already_processed(dir_videos[0]):
                logger.info(f"  Skipping (already processed): {video_dir.name}")
                processed_dirs.add(video_dir)
                continue

            # Check if this subdir is a TV show
            if len(dir_videos) >= 2 and not args.no_tv_show:
                logger.info("#" * 60)
                logger.info(f"# TV Show: {video_dir.name} ({len(dir_videos)} episodes)")
                logger.info("#" * 60)

                output_dir = video_dir / "bluray_output"
                title = video_dir.name

                try:
                    success = process_tv_show(
                        video_files=dir_videos,
                        output_dir=output_dir,
                        title=title,
                        bitrate="15M",
                        create_iso_file=args.iso,
                        keep_m2ts=args.keep_m2ts,
                        skip_encode=args.skip_encode,
                        no_subs=args.no_subs,
                    )
                    if success:
                        success_count += 1
                    else:
                        fail_count += 1
                except Exception as e:
                    logger.error(f"Error processing TV show {video_dir.name}: {e}")
                    fail_count += 1

                processed_dirs.add(video_dir)
            else:
                # Process each video in this dir as individual movie
                for video_file in dir_videos:
                    if not args.force and is_already_processed(video_file):
                        logger.info(f"  Skipping (already processed): {video_file.name}")
                        continue

                    logger.info("#" * 60)
                    logger.info(f"# Movie: {video_file.name}")
                    logger.info("#" * 60)

                    try:
                        success = process_single_file(
                            input_file=video_file,
                            output_dir=None,
                            title=None,
                            bitrate=args.bitrate,
                            create_iso_file=args.iso,
                            keep_m2ts=args.keep_m2ts,
                            skip_encode=args.skip_encode,
                            no_subs=args.no_subs,
                        )
                        if success:
                            success_count += 1
                        else:
                            fail_count += 1
                    except Exception as e:
                        logger.error(f"Error processing {video_file.name}: {e}")
                        fail_count += 1

                processed_dirs.add(video_dir)

        # Summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("BATCH COMPLETE")
        logger.info(f"  Successful: {success_count}")
        logger.info(f"  Failed: {fail_count}")
        logger.info("=" * 60)

        return 0 if fail_count == 0 else 1

    else:
        # Single file processing
        success = process_single_file(
            input_file=input_path,
            output_dir=args.output,
            title=args.title,
            bitrate=args.bitrate,
            create_iso_file=args.iso,
            keep_m2ts=args.keep_m2ts,
            skip_encode=args.skip_encode,
            no_subs=args.no_subs,
        )
        return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
