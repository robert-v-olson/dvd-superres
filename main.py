"""Main entry point for DVD Super Resolution application.

Uses BasicVSR++ for video super-resolution with native temporal consistency.

Two-step workflow:
1. Rip DVD title to TS using VLC (handles CSS encryption)
2. Apply BasicVSR++ super-resolution

Usage:
    # From DVD:
    python main.py dvd.title=2 output.name=MyMovie

    # From existing video file:
    python main.py input=/path/to/video.mkv output.name=MyMovie

    # Use highest quality model:
    python main.py input=video.mkv model.variant=basicvsrpp_ntire_vsr
"""

import os
import sys
import logging
import shutil
import subprocess
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from super_res import SuperResolution, upscale_video

logger = logging.getLogger(__name__)


def setup_logging(config: DictConfig):
    """Setup logging configuration."""
    os.makedirs(config.app.log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(config.app.log_dir, 'dvd_superres.log')),
            logging.StreamHandler()
        ]
    )


def run_command(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run a command and print output."""
    logger.info(f"Running: {' '.join(cmd[:5])}...")
    completed = subprocess.run(
        cmd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.stdout:
        for line in completed.stdout.strip().split('\n')[-10:]:
            logger.info(line)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}")

def find_makemkvcon() -> Path | None:
    """Find MakeMKV command-line tool."""
    # Check PATH first
    makemkv = shutil.which("makemkvcon")
    if makemkv:
        return Path(makemkv)

    # Common install locations on Windows
    candidates = [
        Path(r"C:\Program Files (x86)\MakeMKV\makemkvcon64.exe"),
        Path(r"C:\Program Files (x86)\MakeMKV\makemkvcon.exe"),
        Path(r"C:\Program Files\MakeMKV\makemkvcon64.exe"),
        Path(r"C:\Program Files\MakeMKV\makemkvcon.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def get_longest_title(makemkvcon: Path, disc: str = "disc:0") -> int:
    """Use MakeMKV to find the longest title on a disc.

    Returns the title number (0-indexed as MakeMKV expects).
    """
    import re

    cmd = [
        str(makemkvcon),
        "info",
        disc,
        "--robot",
    ]

    logger.info(f"Scanning disc for titles...")
    result = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    # Parse output for title info
    # Format: TINFO:title_id,attribute_id,code,value
    # Attribute 9 = duration in seconds, Attribute 27 = filename
    titles = {}
    for line in result.stdout.split('\n'):
        # TINFO:0,9,0,"1:28:35"  -> title 0, duration
        match = re.match(r'TINFO:(\d+),9,\d+,"([^"]+)"', line)
        if match:
            title_id = int(match.group(1))
            duration_str = match.group(2)
            # Parse duration "H:MM:SS" to seconds
            parts = duration_str.split(':')
            if len(parts) == 3:
                seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                titles[title_id] = seconds
                logger.info(f"  Title {title_id}: {duration_str} ({seconds}s)")

    if not titles:
        logger.warning("No titles found, defaulting to title 0")
        return 0

    # Return the title with longest duration
    longest = max(titles, key=titles.get)
    logger.info(f"Longest title: {longest} ({titles[longest] // 60} minutes)")
    return longest


def rip_dvd_title(
    drive_path: str,
    title: int,
    output_path: Path,
    vlc_exe: Path = None,
    vlc_plugins: Path = None,
) -> Path:
    """Rip a DVD title using MakeMKV (preferred) or VLC fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    makemkvcon = find_makemkvcon()
    if makemkvcon:
        return _rip_with_makemkv(drive_path, title, output_path, makemkvcon)
    elif vlc_exe and vlc_exe.exists():
        return _rip_with_vlc(drive_path, title, output_path, vlc_exe, vlc_plugins)
    else:
        raise RuntimeError("No DVD ripper found. Please install MakeMKV from https://www.makemkv.com/")


def _rip_with_makemkv(
    drive_path: str,
    title: int,
    output_path: Path,
    makemkvcon: Path,
    retry_count: int = 3,
) -> Path:
    """Rip DVD using MakeMKV - handles CSS and scratched discs well."""
    # MakeMKV outputs to a directory, not a file
    output_dir = output_path.parent / "makemkv_temp"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get drive letter/number - MakeMKV uses disc:X format
    drive_letter = drive_path.rstrip(":/\\")[0].upper()

    # MakeMKV command: mkv disc:0 title output_dir
    # disc:0 is first optical drive, or use drive letter
    cmd = [
        str(makemkvcon),
        "mkv",
        f"disc:0",  # First disc drive (usually D:)
        str(title),  # Title number
        str(output_dir),
        "--progress=-stdout",
        "--robot",
        "--directio=false",  # Disable direct I/O for better error handling
        "-r",  # Read retry count (helps with scratched discs)
    ]

    for attempt in range(retry_count):
        logger.info(f"Ripping DVD title {title} with MakeMKV (attempt {attempt + 1}/{retry_count})")

        # Clean output dir between attempts
        for f in output_dir.glob("*.mkv"):
            f.unlink()

        # Run MakeMKV
        result = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        # Log output
        if result.stdout:
            lines = result.stdout.strip().split('\n')
            # Check for success
            success = any("titles saved" in line for line in lines)
            # Log last few lines
            for line in lines[-15:]:
                logger.info(line)

            if success:
                break

            # Check for read errors
            error_lines = [l for l in lines if "Read Error" in l or "MEDIUM ERROR" in l]
            if error_lines and attempt < retry_count - 1:
                logger.warning(f"Read errors detected, retrying... (attempt {attempt + 2}/{retry_count})")
                continue

    # Find the output MKV file
    mkv_files = list(output_dir.glob("*.mkv"))
    if not mkv_files:
        # Check if there's a partial file we can use
        partial_files = list(output_dir.glob("*.mkv*"))
        if partial_files:
            logger.warning(f"Found partial files: {partial_files}")
        raise RuntimeError(
            f"MakeMKV failed to rip title {title}. "
            f"The disc may be too scratched. Try cleaning the disc or use a different drive."
        )

    # Use the largest MKV file (in case multiple tracks were ripped)
    source_mkv = max(mkv_files, key=lambda f: f.stat().st_size)

    # Move to final location
    final_output = output_path.with_suffix('.mkv')
    shutil.move(str(source_mkv), str(final_output))

    # Cleanup temp directory
    shutil.rmtree(output_dir, ignore_errors=True)

    logger.info(f"Ripped {final_output.stat().st_size / 1024 / 1024:.1f} MB to {final_output}")
    return final_output


def _rip_with_vlc(
    drive_path: str,
    title: int,
    output_path: Path,
    vlc_exe: Path,
    vlc_plugins: Path,
) -> Path:
    """Fallback VLC ripper - may have issues with some discs."""
    env = os.environ.copy()
    env["VLC_PLUGIN_PATH"] = str(vlc_plugins)

    drive = drive_path.replace("\\", "/").rstrip("/")
    if len(drive) == 2 and drive[1] == ":":
        drive = drive + "/"

    dvd_mrl = f"dvd:///{drive}#{title}"
    sout = f"#standard{{access=file,mux=ts,dst={output_path}}}"

    cmd = [
        str(vlc_exe),
        "-I", "dummy",
        "-vvv",
        "--disc-caching=10000",
        "--file-caching=5000",
        dvd_mrl,
        "--sout", sout,
        "--sout-keep",
        "--play-and-exit",
    ]

    logger.info(f"Ripping DVD title {title} to {output_path}")
    logger.info(f"Using MRL: {dvd_mrl}")
    run_command(cmd, env=env)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"VLC failed to create output: {output_path}")

    logger.info(f"Ripped {output_path.stat().st_size / 1024 / 1024:.1f} MB")
    return output_path



def transcode_to_mkv(input_ts: Path, output_mkv: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-fflags", "+genpts+discardcorrupt",
        "-err_detect", "ignore_err",
        "-i", str(input_ts),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-vsync", "cfr",
        "-r", "30000/1001",
        "-c:v", "ffv1",
        "-level", "3",
        "-g", "1",
        "-slicecrc", "1",
        "-c:a", "flac",
        str(output_mkv),
    ]

    logger.info(f"Converting to MKV: {output_mkv}")
    run_command(cmd)
    return output_mkv



@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """Main application entry point."""
    setup_logging(cfg)

    logger.info("=" * 60)
    logger.info("DVD Super Resolution with BasicVSR++")
    logger.info("=" * 60)
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    work_dir = Path(cfg.app.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Determine input source
    input_video = cfg.get('input', None)

    if input_video:
        # Use provided video file
        input_path = Path(input_video)
        if not input_path.exists():
            logger.error(f"Input file not found: {input_path}")
            return 1
        logger.info(f"Using input video: {input_path}")
    else:
        # Rip from DVD
        drive = cfg.dvd.drive_path or "D:/"
        title = cfg.dvd.title

        vlc_exe = Path(cfg.dvd.get('vlc_exe', r"C:\Program Files\VideoLAN\VLC\vlc.exe"))
        vlc_plugins = Path(cfg.dvd.get('vlc_plugins', r"C:\Program Files\VideoLAN\VLC\plugins"))

        # Auto-detect longest title if title is 0
        if title == 0:
            makemkvcon = find_makemkvcon()
            if makemkvcon:
                title = get_longest_title(makemkvcon)
                logger.info(f"Auto-detected longest title: {title}")
            else:
                logger.warning("MakeMKV not found, cannot auto-detect title. Using title 1.")
                title = 1

        logger.info(f"Ripping DVD: {drive} title {title}")

        # rip_dvd_title returns the actual output path (may be .mkv from MakeMKV)
        rip_output = work_dir / f"title{title}.ts"
        input_path = rip_dvd_title(drive, title, rip_output, vlc_exe, vlc_plugins)

        # If VLC was used (TS output), convert to MKV
        if input_path.suffix.lower() == '.ts':
            mkv_path = work_dir / f"title{title}.mkv"
            input_path = transcode_to_mkv(input_path, mkv_path)

    # Setup output path in movie directory structure
    # E:/movies/MovieName/MovieName.mkv
    output_name = cfg.output.get('name', input_path.stem + '_upscaled')
    movie_dir = work_dir / output_name
    movie_dir.mkdir(parents=True, exist_ok=True)
    output_path = movie_dir / f"{output_name}.mkv"

    # Initialize super resolution
    logger.info("Initializing BasicVSR++...")
    super_res = SuperResolution(cfg)

    # Get processing settings
    sequence_length = cfg.processing.get('sequence_length', 30)
    enable_color_stabilization = cfg.processing.get('color_stabilization', True)
    color_stab_ema_alpha = cfg.processing.get('color_stabilization_ema_alpha', 0.3)
    color_stab_flow_threshold = cfg.processing.get('color_stabilization_flow_threshold', 50.0)
    autocrop = cfg.processing.get('autocrop', True)

    # Film grain settings
    grain_cfg = cfg.processing.get('grain', {})
    grain_enabled = grain_cfg.get('enabled', False)
    grain_intensity = grain_cfg.get('intensity', 0.4)

    # Experiment mode: process only a range of frames
    # Set to None for full video, or (start_frame, end_frame) for testing
    # 10 seconds at ~30fps = 300 frames
    EXPERIMENT_MODE = False
    if EXPERIMENT_MODE:
        frame_range = (50000, 50000 + 300)  # 10 seconds starting at frame 50000
        logger.info(f"EXPERIMENT MODE: Processing frames {frame_range[0]} to {frame_range[1]}")
    else:
        frame_range = None

    # Upscale video
    logger.info(f"Upscaling video ({cfg.output.scale_factor}x)...")
    if autocrop:
        logger.info("Auto-crop enabled (will detect and remove letterbox)")
    if enable_color_stabilization:
        logger.info(f"Chroma stabilization enabled (EMA alpha: {color_stab_ema_alpha}, flow threshold: {color_stab_flow_threshold})")
    if grain_enabled:
        logger.info(f"Film grain enabled (intensity: {grain_intensity})")
    success = upscale_video(
        input_video=input_path,
        output_video=output_path,
        super_res=super_res,
        sequence_length=sequence_length,
        enable_color_stabilization=enable_color_stabilization,
        color_stab_ema_alpha=color_stab_ema_alpha,
        color_stab_flow_threshold=color_stab_flow_threshold,
        frame_range=frame_range,
        grain_enabled=grain_enabled,
        grain_intensity=grain_intensity,
        autocrop=autocrop,
    )

    if success:
        logger.info("=" * 60)
        logger.info(f"Complete! Output: {output_path}")
        logger.info("=" * 60)
        return 0
    else:
        logger.error("Upscaling failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
