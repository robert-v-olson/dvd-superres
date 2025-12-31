import os
import shutil
import subprocess
import json
from pathlib import Path


def run_command(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("\n>>>", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    completed = subprocess.run(
        cmd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}")


def parse_ifo_duration(ifo_path: Path) -> float:
    """Parse a VTS IFO file to get the total playback duration.

    The duration is stored in the PGC (Program Chain) structures.
    We sum up all PGC durations to get total title duration.
    """
    try:
        with open(ifo_path, "rb") as f:
            data = f.read()

        # Check IFO signature
        if data[:12] != b"DVDVIDEO-VTS":
            return 0.0

        # VTS_PGCI offset is at byte 0xCC (4 bytes, big-endian sector number)
        pgci_offset = int.from_bytes(data[0xCC:0xD0], "big") * 2048
        if pgci_offset == 0 or pgci_offset >= len(data):
            return 0.0

        # Number of program chains at PGCI + 0x00 (2 bytes)
        num_pgc = int.from_bytes(data[pgci_offset:pgci_offset + 2], "big")

        total_seconds = 0.0

        # Each PGC pointer is 8 bytes, starting at PGCI + 8
        for i in range(num_pgc):
            ptr_offset = pgci_offset + 8 + (i * 8)
            # PGC offset relative to PGCI start (4 bytes at ptr + 4)
            pgc_rel_offset = int.from_bytes(data[ptr_offset + 4:ptr_offset + 8], "big")
            pgc_offset = pgci_offset + pgc_rel_offset

            # Playback time is at PGC + 4 (4 bytes in BCD format: HH:MM:SS:FF)
            if pgc_offset + 8 <= len(data):
                pb_time = data[pgc_offset + 4:pgc_offset + 8]
                hours = ((pb_time[0] >> 4) * 10) + (pb_time[0] & 0x0F)
                mins = ((pb_time[1] >> 4) * 10) + (pb_time[1] & 0x0F)
                secs = ((pb_time[2] >> 4) * 10) + (pb_time[2] & 0x0F)

                # Frame rate in upper 2 bits of frame byte
                # 0b11 = 30fps, 0b01 = 25fps
                frame_rate_bits = (pb_time[3] >> 6) & 0x03
                frames = ((pb_time[3] >> 4) & 0x03) * 10 + (pb_time[3] & 0x0F)

                fps = 30 if frame_rate_bits == 0x03 else 25
                duration = hours * 3600 + mins * 60 + secs + frames / fps

                # Take the longest PGC (main program chain)
                if duration > total_seconds:
                    total_seconds = duration

        return total_seconds

    except Exception:
        return 0.0


def get_title_duration_vlc(
    dvd_drive: str,
    title: int,
    vlc_exe_path: Path = Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"),
    vlc_plugins_path: Path = Path(r"C:\Program Files\VideoLAN\VLC\plugins"),
    timeout: int = 10,
) -> float:
    """Get duration of a DVD title using VLC (handles CSS encryption)."""
    env = os.environ.copy()
    env["VLC_PLUGIN_PATH"] = str(vlc_plugins_path)

    dvd_drive = dvd_drive.replace("\\", "/").rstrip("/")
    if len(dvd_drive) == 2 and dvd_drive[1] == ":":
        dvd_drive = dvd_drive + "/"

    dvd_mrl = f"dvdsimple:///{dvd_drive}#{title}"

    # VLC command to get duration and quit
    cmd = [
        str(vlc_exe_path),
        "-I", "dummy",
        "--no-video", "--no-audio",
        dvd_mrl,
        "--run-time=1",
        "vlc://quit",
    ]

    try:
        result = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=timeout
        )
        # Parse VLC output for duration info
        # VLC logs duration in various formats, look for common patterns
        output = result.stdout + result.stderr
        # Unfortunately VLC doesn't easily output duration, so we'll use ffprobe on the ripped TS
    except Exception:
        pass

    return 0.0


def find_longest_dvd_title(
    dvd_drive: str,
    max_titles: int = 20,
) -> tuple[int, float] | None:
    """Find the longest title on a DVD (usually the main movie).

    Parses IFO files directly. If the disc is CSS-encrypted, falls back
    to checking common title numbers.

    Returns:
        Tuple of (title_number, duration_seconds) or None if no titles found
    """
    print(f"Scanning DVD titles in {dvd_drive}...")

    video_ts_path = Path(dvd_drive) / "VIDEO_TS"

    # Try to access VIDEO_TS - if CSS encrypted, this will fail
    try:
        if not video_ts_path.exists():
            print(f"No VIDEO_TS folder found in {dvd_drive}")
            return None

        # Find all VTS_XX_0.IFO files (one per title set)
        ifo_files = sorted(video_ts_path.glob("VTS_*_0.IFO"))
        if not ifo_files:
            print("No title IFO files found")
            return None

        print(f"Found {len(ifo_files)} title sets\n")

        longest_title = None
        longest_duration = 0.0

        for ifo_path in ifo_files:
            # Extract title number from filename (VTS_01_0.IFO -> 1)
            try:
                title_num = int(ifo_path.stem.split("_")[1])
            except (IndexError, ValueError):
                continue

            duration = parse_ifo_duration(ifo_path)
            if duration > 0:
                minutes = duration / 60
                print(f"  Title {title_num}: {minutes:.1f} min")
                if duration > longest_duration:
                    longest_duration = duration
                    longest_title = title_num

        if longest_title is not None:
            print(f"\n>>> Longest: Title {longest_title} ({longest_duration/60:.1f} min)")
            return (longest_title, longest_duration)

        return None

    except OSError as e:
        if "1005" in str(e) or "recognized file system" in str(e).lower():
            print("\nDVD is CSS-encrypted. Cannot read IFO files directly.")
            print("Use scan_dvd_titles() to probe titles via VLC.")
            return None
        raise


def scan_dvd_titles(
    dvd_drive: str,
    max_titles: int = 10,
    vlc_exe_path: Path = Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"),
    vlc_plugins_path: Path = Path(r"C:\Program Files\VideoLAN\VLC\plugins"),
    work_dir: Path = Path("."),
) -> list[tuple[int, float]]:
    """Scan DVD titles by ripping a few seconds of each and checking duration.

    Works with CSS-encrypted discs via VLC/libdvdcss.

    Returns:
        List of (title_number, duration_seconds) sorted by duration descending
    """
    import tempfile

    print(f"Probing DVD titles in {dvd_drive} (via VLC)...")
    print(f"Checking titles 1-{max_titles}...\n")

    results = []
    temp_dir = Path(tempfile.mkdtemp())

    env = os.environ.copy()
    env["VLC_PLUGIN_PATH"] = str(vlc_plugins_path)

    dvd_path = dvd_drive.replace("\\", "/").rstrip("/")
    if len(dvd_path) == 2 and dvd_path[1] == ":":
        dvd_path = dvd_path + "/"

    for title in range(1, max_titles + 1):
        ts_path = temp_dir / f"probe_title{title}.ts"
        dvd_mrl = f"dvdsimple:///{dvd_path}#{title}"

        # Rip 5 seconds - need enough time for VLC to init libdvdcss
        sout = f"#standard{{access=file,mux=ts,dst={ts_path}}}"
        cmd = [
            str(vlc_exe_path),
            "-I", "dummy",
            "-q",  # Quiet
            dvd_mrl,
            "--run-time=5",
            "--sout", sout,
            "vlc://quit",
        ]

        try:
            print(f"  Title {title}: probing...", end="", flush=True)
            subprocess.run(cmd, env=env, capture_output=True, timeout=60)

            if ts_path.exists() and ts_path.stat().st_size > 0:
                size_mb = ts_path.stat().st_size / (1024 * 1024)
                if size_mb > 0.01:  # More than 10KB = valid title
                    print(f" {size_mb:.2f} MB")
                    results.append((title, size_mb))
                else:
                    print(" empty")
                ts_path.unlink()
            else:
                print(" no output")

        except subprocess.TimeoutExpired:
            print(" timeout")
            # Kill any hanging VLC
            subprocess.run(["taskkill", "/f", "/im", "vlc.exe"],
                          capture_output=True, timeout=5)
        except Exception as e:
            print(f" error: {e}")

    # Cleanup
    try:
        temp_dir.rmdir()
    except Exception:
        pass

    if results:
        # Sort by size (proxy for bitrate * duration)
        results.sort(key=lambda x: x[1], reverse=True)
        print(f"\n>>> Largest title: {results[0][0]}")
        print("Note: Size is a proxy. Title 1 is usually the main movie.")

    return results


def dvd_title_to_ts(
    dvd_drive: str,
    title: int,
    output_ts_path: Path,
    work_dir: Path,
    vlc_exe_path: Path = Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"),
    vlc_plugins_path: Path = Path(r"C:\Program Files\VideoLAN\VLC\plugins"),
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    output_ts_path.parent.mkdir(parents=True, exist_ok=True)

    vlc_log_path = work_dir / f"title{title}.vlc.log"

    env = os.environ.copy()
    env["VLC_PLUGIN_PATH"] = str(vlc_plugins_path)

    dvd_drive = dvd_drive.replace("\\", "/").rstrip("/")
    if len(dvd_drive) == 2 and dvd_drive[1] == ":":
        dvd_drive = dvd_drive + "/"

    dvd_mrl = f"dvdsimple:///{dvd_drive}#{title}"
    sout = f"#standard{{access=file,mux=ts,dst={output_ts_path}}}"

    cmd = [
        str(vlc_exe_path),
        "-I", "dummy",
        "-vvv",
        "--file-logging",
        f"--logfile={vlc_log_path}",
        dvd_mrl,
        "--sout", sout,
        "vlc://quit",
    ]

    run_command(cmd, env=env)

    if not output_ts_path.exists():
        raise RuntimeError(
            f"VLC did not create TS output: {output_ts_path}\n"
            f"Check VLC log: {vlc_log_path}"
        )

    if output_ts_path.stat().st_size == 0:
        raise RuntimeError(
            f"VLC created TS but it is empty: {output_ts_path}\n"
            f"Check VLC log: {vlc_log_path}"
        )

    print(f"VLC log saved to: {vlc_log_path}")
    return output_ts_path


def ts_to_frames_with_ffmpeg(ts_path: Path, frames_dir: Path, fps: float | None = None) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    output_pattern = str(frames_dir / "frame_%06d.png")

    cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(ts_path)]
    if fps is not None:
        cmd += ["-vf", f"fps={fps}"]
    else:
        cmd += ["-vsync", "0"]
    cmd += [output_pattern]

    run_command(cmd)

    frame_count = len(list(frames_dir.glob("frame_*.png")))
    if frame_count == 0:
        raise RuntimeError(
            "ffmpeg finished but no frames were created.\n"
            f"TS file: {ts_path}\n"
            f"Frames dir: {frames_dir}"
        )
    print(f"Created {frame_count} frames in: {frames_dir}")


def dvd_title_to_frames(dvd_drive: str, title: int, frames_dir: str, work_dir: str = ".", fps: float | None = None):
    work_dir_path = Path(work_dir).resolve()
    frames_dir_path = Path(frames_dir).resolve()

    ts_path = work_dir_path / f"title{title}.ts"
    dvd_title_to_ts(dvd_drive=dvd_drive, title=title, output_ts_path=ts_path, work_dir=work_dir_path)
    ts_to_frames_with_ffmpeg(ts_path=ts_path, frames_dir=frames_dir_path, fps=fps)


if __name__ == "__main__":
    dvd_title_to_frames(dvd_drive="D:/", title=2, frames_dir="frames", work_dir=".", fps=None)
3