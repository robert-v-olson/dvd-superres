"""Save processor for headless DVD super resolution with audio/subtitles."""

import os
import time
import logging
import subprocess
import shutil
import threading
import queue
import glob
import re
import cv2
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# FFmpeg path - check common locations
def _find_ffmpeg():
    # Check if in PATH
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg
    # Check WinGet install location
    winget_path = os.path.expanduser('~/AppData/Local/Microsoft/WinGet/Links/ffmpeg.exe')
    if os.path.exists(winget_path):
        return winget_path
    # Fallback
    return 'ffmpeg'

FFMPEG_PATH = _find_ffmpeg()


class SaveProcessor:
    """Headless processor that saves super-res video with audio and subtitles."""

    def __init__(self, dvd_reader, super_resolution, config):
        self.dvd_reader = dvd_reader
        self.super_resolution = super_resolution
        self.config = config

        self.batch_size = config.processing.get('batch_size', 8)
        self.enable_super_res = config.processing.get('enable_super_res', True)

        # Save settings
        save_cfg = config.get('save', {})
        self.include_audio = save_cfg.get('include_audio', True)
        self.include_subtitles = save_cfg.get('include_subtitles', False)
        self.audio_track = save_cfg.get('audio_track', 0)
        self.subtitle_track = save_cfg.get('subtitle_track', 0)
        self.output_name = save_cfg.get('output_name', None)

        self.running = False
        self.frame_count = 0
        self.start_time = 0

        # Threading
        self.input_queue = queue.Queue(maxsize=120)
        self.output_queue = queue.Queue(maxsize=120)

        # Thread pool for parallel disk writes (don't block GPU)
        self.write_executor = ThreadPoolExecutor(max_workers=8)
        self.pending_writes = []

    def _get_output_name(self):
        """Get base output name."""
        if self.output_name:
            return self.output_name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"dvd_superres_{timestamp}"

    def _get_output_path(self):
        """Generate output file path."""
        return os.path.join(self.config.app.output_dir, f"{self._get_output_name()}.mp4")

    def _get_frames_dir(self):
        """Get directory for intermediate frames."""
        return os.path.join(self.config.app.output_dir, f"{self._get_output_name()}_frames")

    def _extract_audio(self, temp_dir):
        """Extract audio from DVD using VLC."""
        audio_path = os.path.join(temp_dir, "audio.aac")
        drive = self.config.dvd.drive_path.rstrip(':\\/')

        logger.info(f"Extracting audio track {self.audio_track}...")

        # Use VLC to extract audio
        cmd = [
            'vlc', '-I', 'dummy',
            f'dvd:///{drive}:/',
            '--sout', f'#transcode{{acodec=mp4a,ab=192}}:std{{access=file,mux=raw,dst={audio_path}}}',
            '--audio-track', str(self.audio_track),
            '--no-video',
            'vlc://quit'
        ]

        try:
            # Run with timeout based on DVD length (estimate 2 hours max)
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            # Don't wait - we'll extract in parallel or skip if it fails
            return audio_path, process
        except Exception as e:
            logger.warning(f"Could not start audio extraction: {e}")
            return None, None

    def _reader_thread(self):
        """Thread that reads frames from DVD."""
        logger.info("Reader thread started")
        while self.running:
            frame = self.dvd_reader.read_frame()
            if frame is None:
                if not self.dvd_reader.is_playing_state():
                    logger.info("DVD playback ended")
                    self.running = False
                    break
                continue
            try:
                self.input_queue.put(frame.copy(), timeout=0.5)
            except queue.Full:
                pass
        self.input_queue.put(None)
        logger.info("Reader thread ended")

    def _get_existing_frames(self, frames_dir):
        """Find already processed frames and return the highest frame number."""
        if not os.path.exists(frames_dir):
            return set(), -1

        existing = set()
        max_frame = -1
        pattern = os.path.join(frames_dir, "frame_*.png")

        for filepath in glob.glob(pattern):
            filename = os.path.basename(filepath)
            match = re.match(r'frame_(\d+)\.png', filename)
            if match:
                frame_num = int(match.group(1))
                existing.add(frame_num)
                max_frame = max(max_frame, frame_num)

        return existing, max_frame

    def _write_frame(self, frame_path, frame_data, frame_num):
        """Write a single frame to disk (called from thread pool)."""
        try:
            cv2.imwrite(frame_path, frame_data)
            self.output_queue.put(frame_num, timeout=5.0)
        except Exception as e:
            logger.error(f"Failed to write frame {frame_num}: {e}")

    def _processor_thread(self, frames_dir, start_frame):
        """Thread that processes frames through super resolution and saves to disk."""
        logger.info(f"Processor thread started (batch_size={self.batch_size}, parallel writes=8)")
        batch = []
        batch_frame_nums = []
        current_frame = start_frame
        pending_futures = []

        while self.running or not self.input_queue.empty():
            try:
                frame = self.input_queue.get(timeout=0.5)
                if frame is None:
                    break
                batch.append(frame)
                batch_frame_nums.append(current_frame)
                current_frame += 1

                if len(batch) >= self.batch_size:
                    if self.enable_super_res:
                        output_frames = self.super_resolution.upscale_batch(batch)
                    else:
                        output_frames = batch

                    # Submit frames to thread pool for parallel disk writes
                    for i, out_frame in enumerate(output_frames):
                        frame_num = batch_frame_nums[i]
                        frame_path = os.path.join(frames_dir, f"frame_{frame_num:08d}.png")
                        # Submit async write - GPU can continue while disk writes happen
                        future = self.write_executor.submit(
                            self._write_frame, frame_path, out_frame.copy(), frame_num
                        )
                        pending_futures.append(future)

                    # Periodically clean up completed futures to avoid memory buildup
                    if len(pending_futures) > 100:
                        pending_futures = [f for f in pending_futures if not f.done()]

                    batch = []
                    batch_frame_nums = []

            except queue.Empty:
                continue

        # Process remaining batch
        if batch:
            if self.enable_super_res:
                output_frames = self.super_resolution.upscale_batch(batch)
            else:
                output_frames = batch

            for i, out_frame in enumerate(output_frames):
                frame_num = batch_frame_nums[i]
                frame_path = os.path.join(frames_dir, f"frame_{frame_num:08d}.png")
                future = self.write_executor.submit(
                    self._write_frame, frame_path, out_frame.copy(), frame_num
                )
                pending_futures.append(future)

        # Wait for all pending writes to complete
        logger.info(f"Waiting for {len(pending_futures)} pending disk writes...")
        for future in pending_futures:
            try:
                future.result(timeout=30)
            except Exception as e:
                logger.error(f"Write failed: {e}")

        self.output_queue.put(None)
        logger.info("Processor thread ended")

    def start(self):
        """Start the save process."""
        logger.info("Starting headless save processor")

        # Setup paths
        frames_dir = self._get_frames_dir()
        output_path = self._get_output_path()
        fps = self.config.app.fps_target

        # Check for existing frames (resume support)
        existing_frames, max_existing = self._get_existing_frames(frames_dir)
        start_frame = 0

        if existing_frames:
            logger.info(f"Found {len(existing_frames)} existing frames (up to frame {max_existing})")
            start_frame = max_existing + 1
            self.frame_count = len(existing_frames)
        else:
            os.makedirs(frames_dir, exist_ok=True)

        # Get output dimensions
        input_h, input_w = self.config.dvd.capture.height, self.config.dvd.capture.width
        output_h, output_w = self.super_resolution.get_output_size(input_h, input_w)

        logger.info(f"Input: {input_w}x{input_h} -> Output: {output_w}x{output_h} ({self.config.output.scale_factor}x)")
        logger.info(f"Frames directory: {frames_dir}")
        logger.info(f"Output file: {output_path}")

        # Open DVD
        self.running = True
        if not self.dvd_reader.open(title=self.config.dvd.title):
            logger.error("Failed to open DVD")
            return False

        # Skip frames if resuming
        if start_frame > 0:
            logger.info(f"Skipping {start_frame} frames to resume from frame {start_frame}...")
            skip_time = (start_frame / fps) * 1000  # Convert to milliseconds
            self.dvd_reader.player.set_time(int(skip_time))
            time.sleep(0.5)  # Let VLC seek

        # Estimate total frames
        estimated_duration = self.dvd_reader.get_duration() or 7200
        estimated_frames = int(estimated_duration * fps)

        # Start reader and processor threads
        reader_thread = threading.Thread(target=self._reader_thread, daemon=True)
        processor_thread = threading.Thread(
            target=self._processor_thread,
            args=(frames_dir, start_frame),
            daemon=True
        )
        reader_thread.start()
        processor_thread.start()

        self.start_time = time.time()

        # Create progress bar
        pbar = tqdm(
            total=estimated_frames,
            initial=self.frame_count,
            desc="Processing",
            unit="frames",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            dynamic_ncols=True
        )

        try:
            while True:
                try:
                    frame_num = self.output_queue.get(timeout=1.0)
                    if frame_num is None:
                        break

                    self.frame_count += 1
                    pbar.update(1)

                    # Update postfix with queue status
                    if self.frame_count % 30 == 0:
                        pbar.set_postfix({
                            'in_q': self.input_queue.qsize(),
                            'out_q': self.output_queue.qsize()
                        }, refresh=False)

                except queue.Empty:
                    if not processor_thread.is_alive() and self.output_queue.empty():
                        break
                    continue

        except KeyboardInterrupt:
            logger.info("\nInterrupted by user - frames saved, can resume later")
            self.running = False
        finally:
            pbar.close()
            self.running = False

            # Wait for threads
            reader_thread.join(timeout=2.0)
            processor_thread.join(timeout=2.0)

            elapsed = time.time() - self.start_time
            new_frames = self.frame_count - len(existing_frames)
            fps_actual = new_frames / elapsed if elapsed > 0 else 0
            logger.info(f"Frame processing complete: {new_frames} new frames in {elapsed:.1f}s ({fps_actual:.1f} fps)")
            logger.info(f"Total frames: {self.frame_count}")

        # Shutdown write executor
        self.write_executor.shutdown(wait=True)

        self.dvd_reader.release()

        # Now encode all frames to video with FFmpeg
        if self.frame_count > 0:
            self._encode_video(frames_dir, output_path, fps)

        return True

    def _encode_video(self, frames_dir, output_path, fps):
        """Encode all frames to video using FFmpeg."""
        logger.info("=" * 60)
        logger.info("Encoding frames to video...")

        temp_video_path = output_path.replace('.mp4', '_temp.mp4')
        frame_pattern = os.path.join(frames_dir, "frame_%08d.png")

        # Count actual frames
        frame_files = glob.glob(os.path.join(frames_dir, "frame_*.png"))
        total_frames = len(frame_files)

        logger.info(f"Using FFmpeg: {FFMPEG_PATH}")
        logger.info(f"Encoding {total_frames} frames at {fps} fps")

        ffmpeg_cmd = [
            FFMPEG_PATH, '-y',
            '-framerate', str(fps),
            '-i', frame_pattern,
            '-c:v', 'libx264',
            '-preset', 'medium',
            '-crf', '18',
            '-pix_fmt', 'yuv420p',
            temp_video_path if self.include_audio else output_path
        ]

        logger.info(f"Running: {' '.join(ffmpeg_cmd)}")

        # Run FFmpeg with progress
        process = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        # Show encoding progress
        pbar = tqdm(total=total_frames, desc="Encoding video", unit="frames")

        # FFmpeg outputs to stderr
        while True:
            line = process.stderr.readline()
            if not line and process.poll() is not None:
                break
            line = line.decode('utf-8', errors='ignore')
            # Parse frame progress from FFmpeg output
            if 'frame=' in line:
                try:
                    frame_match = re.search(r'frame=\s*(\d+)', line)
                    if frame_match:
                        current_frame = int(frame_match.group(1))
                        pbar.n = current_frame
                        pbar.refresh()
                except:
                    pass

        pbar.close()
        process.wait()

        if process.returncode != 0:
            logger.error("FFmpeg encoding failed")
            return False

        logger.info("Video encoding complete")

        # Mux audio if needed
        if self.include_audio:
            self._mux_audio(temp_video_path, output_path)

        logger.info(f"Save complete: {output_path}")

        # Ask about cleanup
        logger.info(f"Frames saved in: {frames_dir}")
        logger.info("You can delete this folder to free up space, or keep it to re-encode later")

        return True

    def _mux_audio(self, video_path, output_path):
        """Mux audio from DVD into the video file."""
        drive = self.config.dvd.drive_path.rstrip(':\\/')
        dvd_uri = f'dvd:///{drive}:/'

        logger.info("Muxing audio from DVD...")

        # Use FFmpeg to mux audio directly from DVD
        mux_cmd = [
            FFMPEG_PATH, '-y',
            '-i', video_path,  # Super-res video
            '-i', dvd_uri,  # DVD for audio
            '-map', '0:v:0',  # Video from first input
            '-map', f'1:a:{self.audio_track}',  # Audio from DVD
            '-c:v', 'copy',  # Copy video stream
            '-c:a', 'aac', '-b:a', '192k',  # Encode audio
            '-shortest',  # End when shortest stream ends
        ]

        # Add subtitles if requested
        if self.include_subtitles:
            mux_cmd.extend(['-map', f'1:s:{self.subtitle_track}', '-c:s', 'mov_text'])

        mux_cmd.append(output_path)

        try:
            logger.info(f"Running: {' '.join(mux_cmd)}")
            result = subprocess.run(mux_cmd, capture_output=True, text=True, timeout=300)
            if result.returncode == 0:
                logger.info("Audio muxing complete")
                os.remove(video_path)  # Remove temp video
            else:
                logger.warning(f"Audio muxing failed: {result.stderr}")
                # Keep video without audio
                os.rename(video_path, output_path)
        except subprocess.TimeoutExpired:
            logger.warning("Audio muxing timed out")
            os.rename(video_path, output_path)
        except Exception as e:
            logger.warning(f"Audio muxing error: {e}")
            os.rename(video_path, output_path)
