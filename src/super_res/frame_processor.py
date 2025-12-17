"""Frame processor for coordinating DVD reading and super resolution."""

import cv2
import time
import logging
import threading
import queue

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
        self.batch_size = config.processing.get('batch_size', 4)
        self.buffer_size = config.processing.get('buffer_size', 60)  # Frames to buffer ahead

        self.running = False
        self.video_writer = None
        self.frame_count = 0
        self.start_time = 0
        self.window_created = False

        # Threading for producer/consumer pattern
        self.input_queue = queue.Queue(maxsize=self.buffer_size)
        self.output_queue = queue.Queue(maxsize=self.buffer_size)
        self.processing_thread = None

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

    def _reader_thread(self):
        """Thread that reads frames from DVD and queues them."""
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
                self.input_queue.put(frame.copy(), timeout=0.1)
            except queue.Full:
                pass  # Skip if buffer full, we'll catch up
        self.input_queue.put(None)  # Signal end
        logger.info("Reader thread ended")

    def _processor_thread(self):
        """Thread that processes frames through super resolution."""
        logger.info(f"Processor thread started (batch_size={self.batch_size})")
        batch = []

        while self.running:
            try:
                frame = self.input_queue.get(timeout=0.1)
                if frame is None:
                    break
                batch.append(frame)

                # Process when batch is full or input is empty
                if len(batch) >= self.batch_size or self.input_queue.empty():
                    if self.enable_super_res:
                        output_frames = self.super_resolution.upscale_batch(batch)
                    else:
                        output_frames = batch

                    for out_frame in output_frames:
                        try:
                            self.output_queue.put(out_frame, timeout=1.0)
                        except queue.Full:
                            pass  # Drop if display can't keep up
                    batch = []

            except queue.Empty:
                continue

        # Process remaining frames
        if batch:
            if self.enable_super_res:
                output_frames = self.super_resolution.upscale_batch(batch)
            else:
                output_frames = batch
            for out_frame in output_frames:
                try:
                    self.output_queue.put(out_frame, timeout=0.1)
                except queue.Full:
                    pass

        self.output_queue.put(None)  # Signal end
        logger.info("Processor thread ended")

    def _process_loop(self):
        """Main display loop - plays frames at target FPS."""
        logger.info(f"Starting playback (target {self.fps_target} FPS, buffer {self.buffer_size} frames)")

        # Start reader and processor threads
        reader_thread = threading.Thread(target=self._reader_thread, daemon=True)
        self.processing_thread = threading.Thread(target=self._processor_thread, daemon=True)
        reader_thread.start()
        self.processing_thread.start()

        # Wait for buffer to fill before starting playback
        logger.info("Buffering...")
        while self.output_queue.qsize() < min(self.buffer_size // 2, 30) and self.running:
            time.sleep(0.1)
            if not reader_thread.is_alive() and not self.processing_thread.is_alive():
                break
        logger.info(f"Buffer ready ({self.output_queue.qsize()} frames), starting playback")

        self.start_time = time.time()
        last_log_time = self.start_time
        frame_interval = 1.0 / self.fps_target
        next_frame_time = time.time()
        output_frame = None

        try:
            while self.running:
                try:
                    output_frame = self.output_queue.get(timeout=0.5)
                    if output_frame is None:
                        logger.info("End of processed frames")
                        break
                except queue.Empty:
                    if not self.processing_thread.is_alive():
                        break
                    continue

                # Wait until it's time to display this frame
                now = time.time()
                if now < next_frame_time:
                    time.sleep(next_frame_time - now)
                next_frame_time = time.time() + frame_interval

                # Display
                if self.display_output:
                    try:
                        if not self.window_created:
                            cv2.namedWindow('DVD Super Resolution', cv2.WINDOW_NORMAL)
                            cv2.resizeWindow('DVD Super Resolution', output_frame.shape[1], output_frame.shape[0])
                            self.window_created = True

                        cv2.imshow('DVD Super Resolution', output_frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord('q'), 27):
                            logger.info("User quit")
                            self.running = False
                            break
                    except cv2.error as e:
                        logger.warning(f"Display error: {e}")
                        self.display_output = False

                # Save
                if self.save_to_file and self.video_writer:
                    self.video_writer.write(output_frame)

                self.frame_count += 1

                # Log stats every second
                now = time.time()
                if now - last_log_time >= 1.0:
                    elapsed = now - self.start_time
                    fps = self.frame_count / elapsed if elapsed > 0 else 0
                    buf = self.output_queue.qsize()
                    h, w = output_frame.shape[:2]
                    logger.info(f"Frames: {self.frame_count} | FPS: {fps:.1f} | Buffer: {buf} | Output: {w}x{h}")
                    last_log_time = now

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.running = False
            reader_thread.join(timeout=1.0)
            if self.processing_thread:
                self.processing_thread.join(timeout=1.0)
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
