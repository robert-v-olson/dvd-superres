"""DVD Reader module using VLC to handle encrypted DVDs."""

import vlc
import numpy as np
import cv2
import time
import logging
import ctypes
import os
from typing import Optional
import platform

logger = logging.getLogger(__name__)

# Correct callback type definition
CorrectVideoLockCb = ctypes.CFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))


class DVDReader:
    """Read and decode DVD content using VLC player with encryption support."""

    def __init__(self, config):
        """
        Initialize DVD reader.

        Args:
            config: Hydra configuration object
        """
        self.config = config
        self.drive_path = config.dvd.drive_path or self._detect_dvd_drive()
        self.width = config.dvd.capture.width
        self.height = config.dvd.capture.height
        self.fps = config.dvd.capture.fps

        # Frame buffer setup - RV32 is BGRA (4 bytes per pixel)
        self.size = self.width * self.height * 4
        self.buf = (ctypes.c_ubyte * self.size)()
        self.buf_p = ctypes.cast(self.buf, ctypes.c_void_p)

        self.current_frame = None
        self.frame_ready = False

        # Initialize VLC instance with DVD support
        # --vout=dummy prevents VLC from creating its own video window
        vlc_args = [
            '--no-video-title-show',
            '--no-audio',
            '--vout=dummy',  # Disable VLC's video output window
            '--no-xlib',     # Disable X11 (for Linux compatibility)
        ]

        self.instance = vlc.Instance(' '.join(vlc_args))
        self.player = self.instance.media_player_new()
        self.media = None
        self.is_playing = False

        # Setup callbacks
        self._setup_callbacks()

        logger.info(f"DVD Reader initialized for drive: {self.drive_path}")

    def _detect_dvd_drive(self) -> str:
        """Auto-detect DVD drive path based on platform."""
        system = platform.system()

        if system == 'Windows':
            import string
            for letter in string.ascii_uppercase:
                drive = f'{letter}:'
                if os.path.exists(drive):
                    try:
                        if os.path.exists(os.path.join(drive, 'VIDEO_TS')):
                            logger.info(f"Detected DVD at {drive}")
                            return drive
                    except:
                        pass
            return 'D:'

        elif system == 'Linux':
            return '/dev/dvd'

        elif system == 'Darwin':
            return '/dev/disk2'

        return '/dev/dvd'

    def _setup_callbacks(self):
        """Setup VLC video callbacks for frame capture."""

        # Lock callback - provides buffer pointer to VLC
        @CorrectVideoLockCb
        def _lock(opaque, planes):
            planes[0] = self.buf_p
            return None

        # Display callback - called when frame is ready
        @vlc.CallbackDecorators.VideoDisplayCb
        def _display(opaque, picture):
            try:
                # Convert buffer to numpy array
                img_array = np.frombuffer(self.buf, dtype=np.uint8)
                img_array = img_array.reshape((self.height, self.width, 4))
                # Convert BGRA to BGR for OpenCV
                self.current_frame = cv2.cvtColor(img_array, cv2.COLOR_BGRA2BGR)
                self.frame_ready = True
            except Exception as e:
                logger.error(f"Display callback error: {e}")

        # Store references to prevent garbage collection
        self._lock_cb = _lock
        self._display_cb = _display

        # Use the direct libvlc function for setting callbacks
        vlc.libvlc_video_set_callbacks(
            self.player,
            self._lock_cb,
            None,  # unlock callback (not needed)
            self._display_cb,
            None   # opaque pointer
        )

        # Set fixed video format - RV32 is BGRA
        self.player.video_set_format(
            "RV32",
            self.width,
            self.height,
            self.width * 4  # pitch = width * bytes_per_pixel
        )

        logger.info(f"VLC callbacks configured: {self.width}x{self.height} RV32")

    def open(self, title: int = 1) -> bool:
        """
        Open DVD and start playback.

        Args:
            title: DVD title number to play

        Returns:
            True if successful, False otherwise
        """
        try:
            drive_letter = self.drive_path.rstrip(':\\/')

            # Open DVD - use dvd:// protocol for encryption support
            dvd_uri = f'dvd:///{drive_letter}:/'
            logger.info(f"Opening DVD: {dvd_uri}")

            self.media = self.instance.media_new(dvd_uri)
            self.player.set_media(self.media)
            self.player.play()

            # Wait for playback to start
            logger.info("Waiting for playback to start...")
            for i in range(100):  # Wait up to 10 seconds
                time.sleep(0.1)
                state = self.player.get_state()
                if state == vlc.State.Playing:
                    logger.info(f"Player state: Playing after {(i+1)*0.1:.1f}s")
                    break
                elif state == vlc.State.Error:
                    logger.error("VLC playback error")
                    return False
                elif state == vlc.State.Ended:
                    logger.error("VLC playback ended immediately")
                    return False

            # Wait for DVD to initialize
            time.sleep(1)

            # Navigate to the requested title using VLC's title API
            title_count = self.player.get_title_count()
            logger.info(f"DVD has {title_count} titles")

            if title_count > 0 and title <= title_count:
                logger.info(f"Selecting title {title}...")
                # Title index is 0-based in VLC API
                self.player.set_title(title - 1)
                time.sleep(1)  # Wait for title change

            # Wait for frames to start coming
            time.sleep(1)

            # Log actual video size from VLC
            actual_width = self.player.video_get_width()
            actual_height = self.player.video_get_height()
            logger.info(f"Actual video size from VLC: {actual_width}x{actual_height}")

            if self.config.dvd.start_time > 0:
                self.player.set_time(int(self.config.dvd.start_time * 1000))

            self.is_playing = True
            logger.info(f"DVD playback started: {self.width}x{self.height}")

            # Small delay to let VLC's display settle before OpenCV creates its window
            time.sleep(0.5)
            return True

        except Exception as e:
            logger.error(f"Failed to open DVD: {e}")
            import traceback
            traceback.print_exc()
            return False

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Get the current frame.

        Returns:
            Frame as numpy array (BGR format) or None if not available
        """
        if not self.is_playing:
            return None

        if self.current_frame is not None:
            return self.current_frame.copy()

        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def get_position(self) -> float:
        """Get current playback position (0.0 to 1.0)."""
        if self.player:
            return self.player.get_position()
        return 0.0

    def get_time(self) -> int:
        """Get current playback time in milliseconds."""
        if self.player:
            return self.player.get_time()
        return 0

    def is_playing_state(self) -> bool:
        """Check if DVD is currently playing."""
        if self.player:
            state = self.player.get_state()
            return state in (vlc.State.Playing, vlc.State.Paused,
                           vlc.State.Opening, vlc.State.Buffering)
        return False

    def stop(self):
        """Stop DVD playback."""
        if self.player:
            self.player.stop()
            self.is_playing = False
            logger.info("DVD playback stopped")

    def release(self):
        """Release VLC resources."""
        self.stop()
        if self.player:
            self.player.release()
        if self.instance:
            self.instance.release()
        logger.info("DVD reader released")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
