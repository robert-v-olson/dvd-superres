"""Frame processor for coordinating DVD reading and super resolution."""

import cv2
import numpy as np
import time
import logging
from typing import Optional
from queue import Queue
from threading import Thread

logger = logging.getLogger(__name__)


class FrameProcessor:
    """Coordinates frame capture, processing, and display/output."""

    def __init__(self, dvd_reader, super_resolution, config):
        """
        Initialize frame processor.

        Args:
            dvd_reader: DVDReader instance
            super_resolution: SuperResolution instance
            config: Hydra configuration object
        """
        self.dvd_reader = dvd_reader
        self.super_resolution = super_resolution
        self.config = config

        self.display_output = config.app.display_output
        self.save_to_file = config.app.save_to_file
        self.fps_target = config.app.fps_target
        self.enable_super_res = config.processing.get('enable_super_res', True)

        self.frame_buffer = Queue(maxsize=config.processing.buffer_size)
        self.running = False
        self.video_writer = None

        # Performance metrics
        self.frame_count = 0
        self.total_time = 0.0
        self.fps_actual = 0.0
        self.window_created = False

    def start(self):
        """Start processing pipeline."""
        logger.info("Starting frame processor")
        self.running = True

        # Open DVD
        if not self.dvd_reader.open(title=self.config.dvd.title):
            logger.error("Failed to open DVD")
            return False

        # Setup output if saving to file
        if self.save_to_file:
            self._setup_video_writer()

        # Log output resolution
        input_h, input_w = self.config.dvd.capture.height, self.config.dvd.capture.width
        output_h, output_w = self.super_resolution.get_output_size(input_h, input_w)
        logger.info(f"Input resolution: {input_w}x{input_h}")
        logger.info(f"Output resolution: {output_w}x{output_h} ({self.config.output.scale_factor}x upscale)")

        # Start processing loop
        self._process_loop()

        return True

    def _setup_video_writer(self):
        """Setup video writer for saving output."""
        import os
        from datetime import datetime

        # Create output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            self.config.app.output_dir,
            f"dvd_superres_{timestamp}.{self.config.output.format}"
        )

        # Get output dimensions
        h, w = self.super_resolution.get_output_size(
            self.config.dvd.capture.height,
            self.config.dvd.capture.width
        )

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*self.config.output.codec)
        self.video_writer = cv2.VideoWriter(
            output_path,
            fourcc,
            self.fps_target,
            (w, h)
        )

        logger.info(f"Saving output to {output_path}")

    def _process_loop(self):
        """Main processing loop."""
        logger.info("Starting processing loop")

        frame_time = 1.0 / self.fps_target
        last_display_time = time.time()

        try:
            while self.running:
                loop_start = time.time()

                # Read frame from DVD
                frame = self.dvd_reader.read_frame()

                if frame is None:
                    # Check if DVD is still playing
                    if not self.dvd_reader.is_playing_state():
                        logger.info("DVD playback ended")
                        break
                    continue

                # Process frame through super resolution (if enabled)
                if self.enable_super_res:
                    output_frame = self.super_resolution.upscale_frame(frame)
                    if output_frame is None:
                        continue
                else:
                    output_frame = frame

                # Display frame
                if self.display_output:
                    try:
                        # Create window on first frame to avoid race condition with VLC
                        if not self.window_created:
                            cv2.namedWindow('Super Resolution DVD', cv2.WINDOW_NORMAL)
                            cv2.resizeWindow('Super Resolution DVD', output_frame.shape[1], output_frame.shape[0])
                            self.window_created = True

                        cv2.imshow('Super Resolution DVD', output_frame)

                        # Check for quit key
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q') or key == 27:  # 'q' or ESC
                            logger.info("User requested quit")
                            break
                    except cv2.error as e:
                        logger.warning(f"Display error: {e}")
                        self.display_output = False

                # Save frame
                if self.save_to_file and self.video_writer:
                    self.video_writer.write(output_frame)

                # Update metrics
                self.frame_count += 1
                processing_time = time.time() - loop_start
                self.total_time += processing_time

                # Calculate and display FPS every second
                current_time = time.time()
                if current_time - last_display_time >= 1.0:
                    self.fps_actual = self.frame_count / self.total_time
                    logger.info(
                        f"Processed {self.frame_count} frames | "
                        f"FPS: {self.fps_actual:.2f} | "
                        f"Processing time: {processing_time*1000:.2f}ms"
                    )
                    last_display_time = current_time

                # Frame rate limiting
                elapsed = time.time() - loop_start
                if elapsed < frame_time:
                    time.sleep(frame_time - elapsed)

        except KeyboardInterrupt:
            logger.info("Processing interrupted by user")

        except Exception as e:
            logger.error(f"Error in processing loop: {e}", exc_info=True)

        finally:
            self._cleanup()

    def _cleanup(self):
        """Cleanup resources."""
        logger.info(f"Processed {self.frame_count} frames total")
        logger.info(f"Average FPS: {self.fps_actual:.2f}")

        self.running = False

        if self.video_writer:
            self.video_writer.release()

        if self.window_created:
            cv2.destroyAllWindows()

        self.dvd_reader.release()

        logger.info("Cleanup complete")

    def stop(self):
        """Stop processing."""
        self.running = False
