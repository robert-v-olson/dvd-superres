"""DVD Reader module using VLC to handle encrypted DVDs."""

import vlc
import numpy as np
import cv2
import time
import logging
import ctypes
import os
import platform

logger = logging.getLogger(__name__)

# Callback type for VLC video lock
VideoLockCb = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))


class DVDReader:
    """Read and decode DVD content using VLC with CSS decryption support."""

    def __init__(self, config):
        self.config = config
        self.drive_path = config.dvd.drive_path or self._detect_dvd_drive()
        self.width = config.dvd.capture.width
        self.height = config.dvd.capture.height

        # Frame buffer - RV32 is BGRA (4 bytes per pixel)
        self.buf = (ctypes.c_ubyte * (self.width * self.height * 4))()
        self.buf_p = ctypes.cast(self.buf, ctypes.c_void_p)
        self.current_frame = None

        # VLC setup with no video output window
        self.instance = vlc.Instance('--no-video-title-show --no-audio --vout=dummy')
        self.player = self.instance.media_player_new()
        self.media = None
        self.is_playing = False

        self._setup_callbacks()
        logger.info(f"DVD Reader initialized: {self.drive_path}")

    def _detect_dvd_drive(self) -> str:
        """Auto-detect DVD drive."""
        if platform.system() == 'Windows':
            import string
            for letter in string.ascii_uppercase:
                drive = f'{letter}:'
                if os.path.exists(os.path.join(drive, 'VIDEO_TS')):
                    logger.info(f"Found DVD at {drive}")
                    return drive
            return 'D:'
        return '/dev/dvd'

    def _setup_callbacks(self):
        """Setup VLC video callbacks for frame capture."""

        @VideoLockCb
        def lock_cb(opaque, planes):
            planes[0] = self.buf_p
            return None

        @vlc.CallbackDecorators.VideoDisplayCb
        def display_cb(opaque, picture):
            try:
                arr = np.frombuffer(self.buf, dtype=np.uint8).reshape((self.height, self.width, 4))
                self.current_frame = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            except Exception as e:
                logger.error(f"Frame capture error: {e}")

        # Store references to prevent garbage collection
        self._lock_cb = lock_cb
        self._display_cb = display_cb

        vlc.libvlc_video_set_callbacks(self.player, self._lock_cb, None, self._display_cb, None)
        self.player.video_set_format("RV32", self.width, self.height, self.width * 4)
        logger.info(f"VLC configured: {self.width}x{self.height}")

    def open(self, title: int = 1) -> bool:
        """Open DVD and start playback of specified title."""
        try:
            drive = self.drive_path.rstrip(':\\/')
            dvd_uri = f'dvd:///{drive}:/'
            logger.info(f"Opening: {dvd_uri}")

            self.media = self.instance.media_new(dvd_uri)
            self.player.set_media(self.media)
            self.player.play()

            # Wait for playback
            logger.info("Waiting for playback...")
            for i in range(50):  # 5 seconds max
                time.sleep(0.1)
                state = self.player.get_state()
                if state == vlc.State.Playing:
                    logger.info(f"Playing after {(i+1)*0.1:.1f}s")
                    break
                if state in (vlc.State.Error, vlc.State.Ended):
                    logger.error(f"Playback failed: {state}")
                    return False

            time.sleep(0.5)  # Let DVD initialize

            # Select title
            title_count = self.player.get_title_count()
            logger.info(f"DVD has {title_count} titles")
            if title_count > 0 and title <= title_count:
                logger.info(f"Selecting title {title}")
                self.player.set_title(title - 1)
                time.sleep(0.5)

            # Skip to start time if specified
            if self.config.dvd.start_time > 0:
                self.player.set_time(int(self.config.dvd.start_time * 1000))

            self.is_playing = True
            w, h = self.player.video_get_width(), self.player.video_get_height()
            logger.info(f"Playback started: {w}x{h}")
            return True

        except Exception as e:
            logger.error(f"Failed to open DVD: {e}")
            return False

    def read_frame(self):
        """Get current frame (BGR format)."""
        if not self.is_playing or self.current_frame is None:
            return None
        return self.current_frame

    def is_playing_state(self) -> bool:
        """Check if DVD is playing."""
        if self.player:
            return self.player.get_state() in (vlc.State.Playing, vlc.State.Paused, vlc.State.Buffering)
        return False

    def get_duration(self) -> float:
        """Get duration of current title in seconds."""
        if self.player:
            duration_ms = self.player.get_length()
            if duration_ms > 0:
                return duration_ms / 1000.0
        return None

    def stop(self):
        """Stop playback."""
        if self.player:
            self.player.stop()
            self.is_playing = False

    def release(self):
        """Release resources."""
        self.stop()
        if self.player:
            self.player.release()
        if self.instance:
            self.instance.release()
        logger.info("DVD reader released")
