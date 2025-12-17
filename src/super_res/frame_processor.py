"""Frame processor for coordinating DVD reading and super resolution."""

import cv2
import time
import logging

logger = logging.getLogger(__name__)


class FrameProcessor:
    """Coordinates frame capture, processing, and display/output."""

    def __init__(self, dvd_reader, super_resolution, config):
        self.dvd_reader = dvd_reader
        self.super_resolution = super_resolution
        self.config = config

        self.display_output = config.app.display_output
        self.save_to_file = config.app.save_to_file
        self.fps_target = config.app.fps_target
        self.enable_super_res = config.processing.get('enable_super_res', True)

        self.running = False
        self.video_writer = None
        self.frame_count = 0
        self.start_time = 0
        self.window_created = False

    def start(self):
        """Start processing pipeline."""
        logger.info("Starting frame processor")
        self.running = True

        if not self.dvd_reader.open(title=self.config.dvd.title):
            logger.error("Failed to open DVD")
            return False

        if self.save_to_file:
            self._setup_video_writer()

        # Log resolution info
        input_h, input_w = self.config.dvd.capture.height, self.config.dvd.capture.width
        output_h, output_w = self.super_resolution.get_output_size(input_h, input_w)
        logger.info(f"Input: {input_w}x{input_h} -> Output: {output_w}x{output_h} ({self.config.output.scale_factor}x)")

        self._process_loop()
        return True

    def _setup_video_writer(self):
        """Setup video writer for saving output."""
        import os
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            self.config.app.output_dir,
            f"dvd_superres_{timestamp}.{self.config.output.format}"
        )

        h, w = self.super_resolution.get_output_size(
            self.config.dvd.capture.height,
            self.config.dvd.capture.width
        )

        fourcc = cv2.VideoWriter_fourcc(*self.config.output.codec)
        self.video_writer = cv2.VideoWriter(output_path, fourcc, self.fps_target, (w, h))
        logger.info(f"Saving output to {output_path}")

    def _process_loop(self):
        """Main processing loop."""
        logger.info("Starting processing loop")
        self.start_time = time.time()
        last_log_time = self.start_time

        try:
            while self.running:
                loop_start = time.time()

                # Get frame from DVD
                frame = self.dvd_reader.read_frame()
                if frame is None:
                    if not self.dvd_reader.is_playing_state():
                        logger.info("DVD playback ended")
                        break
                    continue

                # Upscale if enabled
                if self.enable_super_res:
                    output_frame = self.super_resolution.upscale_frame(frame)
                    if output_frame is None:
                        continue
                else:
                    output_frame = frame

                # Display
                if self.display_output:
                    try:
                        if not self.window_created:
                            cv2.namedWindow('DVD Super Resolution', cv2.WINDOW_NORMAL)
                            cv2.resizeWindow('DVD Super Resolution', output_frame.shape[1], output_frame.shape[0])
                            self.window_created = True

                        cv2.imshow('DVD Super Resolution', output_frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord('q'), 27):  # q or ESC
                            logger.info("User quit")
                            break
                    except cv2.error as e:
                        logger.warning(f"Display error: {e}")
                        self.display_output = False

                # Save
                if self.save_to_file and self.video_writer:
                    self.video_writer.write(output_frame)

                self.frame_count += 1

                # Log FPS every second
                now = time.time()
                if now - last_log_time >= 1.0:
                    elapsed = now - self.start_time
                    fps = self.frame_count / elapsed if elapsed > 0 else 0
                    proc_ms = (now - loop_start) * 1000
                    h, w = output_frame.shape[:2]
                    logger.info(f"Frames: {self.frame_count} | FPS: {fps:.1f} | Frame time: {proc_ms:.1f}ms | Output: {w}x{h}")
                    last_log_time = now

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self._cleanup()

    def _cleanup(self):
        """Cleanup resources."""
        elapsed = time.time() - self.start_time if self.start_time else 0
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        logger.info(f"Total: {self.frame_count} frames in {elapsed:.1f}s ({fps:.1f} FPS)")

        self.running = False
        if self.video_writer:
            self.video_writer.release()
        if self.window_created:
            cv2.destroyAllWindows()
        self.dvd_reader.release()

    def stop(self):
        """Stop processing."""
        self.running = False
