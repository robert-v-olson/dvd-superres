"""Optical-flow-guided chroma stabilization in LAB color space.

Uses RAFT optical flow to find pixel correspondences between frames,
then applies EMA smoothing to the A/B (chroma) channels only.
Luminance (L channel) is preserved exactly, avoiding any structural changes.

This approach:
1. Preserves all structural/detail information (L channel untouched)
2. Smooths color drift using flow-guided correspondences
3. Uses EMA for temporally smooth corrections
4. Avoids ghosting by not warping pixels - only transferring color info
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ChromaStabilizer:
    """Flow-guided chroma stabilization in LAB space.

    For each pixel, finds its corresponding location in adjacent frames
    using optical flow, then applies EMA smoothing to chroma values.
    """

    # Max height for flow computation (RAFT memory scales quadratically)
    FLOW_MAX_HEIGHT = 480

    def __init__(
        self,
        device: str = None,
        ema_alpha: float = 0.3,
        flow_threshold: float = 50.0,
    ):
        """Initialize chroma stabilizer.

        Args:
            device: CUDA device or CPU. Auto-detected if None.
            ema_alpha: EMA smoothing factor (0-1). Lower = more smoothing.
                      0.3 means new_chroma = 0.3 * current + 0.7 * previous
            flow_threshold: Max flow magnitude to trust (pixels at low res).
                           High flow = scene change, don't smooth.
        """
        self.ema_alpha = ema_alpha
        self.flow_threshold = flow_threshold

        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Lazy load RAFT
        self.model = None
        self.transforms = None

    def _load_raft(self):
        """Lazy load RAFT model."""
        if self.model is not None:
            return

        logger.info("Loading RAFT optical flow model...")
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

        weights = Raft_Small_Weights.DEFAULT
        self.model = raft_small(weights=weights, progress=True)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.transforms = weights.transforms()
        logger.info("RAFT loaded successfully")

    def _preprocess_for_flow(self, frame: np.ndarray) -> torch.Tensor:
        """Convert BGR frame to tensor for RAFT, downsampled."""
        # BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Downsample for flow computation
        h, w = rgb.shape[:2]
        if h > self.FLOW_MAX_HEIGHT:
            scale = self.FLOW_MAX_HEIGHT / h
            new_w = int(w * scale)
            new_w = new_w - (new_w % 2)  # Ensure even
            rgb = cv2.resize(rgb, (new_w, self.FLOW_MAX_HEIGHT), interpolation=cv2.INTER_AREA)

        # HWC to CHW, normalize to [0, 1]
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0).to(self.device)

    def _compute_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """Compute optical flow from frame1 to frame2.

        Returns flow field at original resolution as numpy array (H, W, 2).
        """
        self._load_raft()

        orig_h, orig_w = frame1.shape[:2]

        # Preprocess (includes downsampling)
        t1 = self._preprocess_for_flow(frame1)
        t2 = self._preprocess_for_flow(frame2)

        _, _, small_h, small_w = t1.shape
        scale = orig_h / small_h

        # Apply RAFT transforms
        img1, img2 = self.transforms(t1, t2)

        with torch.no_grad():
            flow_predictions = self.model(img1, img2)
            flow = flow_predictions[-1]  # (1, 2, H, W)

        # Upscale flow to original resolution
        flow = F.interpolate(flow, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
        # Scale flow values (flow is in pixels)
        flow = flow * scale

        # Convert to numpy (H, W, 2)
        flow = flow.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return flow

    def _get_chroma_from_correspondence(
        self,
        prev_lab: np.ndarray,
        flow: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get chroma values from previous frame using flow correspondences.

        Args:
            prev_lab: Previous frame in LAB (H, W, 3)
            flow: Flow field from prev to current (H, W, 2)

        Returns:
            Tuple of (A channel, B channel) from previous frame at corresponding locations,
            and validity mask.
        """
        h, w = prev_lab.shape[:2]

        # Create coordinate grids
        y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

        # Flow points from prev to current, so to go back:
        # For each pixel (x, y) in current, the corresponding pixel in prev is at (x - flow_x, y - flow_y)
        # But our flow is prev->current, so we need to sample prev at (x, y) to get current's correspondence
        # Actually, remap needs the inverse: where in prev does each current pixel come from
        # flow[y, x] tells us where (y, x) in prev moves to in current
        # We need inverse: for each (y, x) in current, where did it come from in prev?
        # Approximation: use forward flow and just shift coordinates

        src_x = (x_coords + flow[:, :, 0]).astype(np.float32)
        src_y = (y_coords + flow[:, :, 1]).astype(np.float32)

        # Compute flow magnitude for validity mask
        flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)

        # Valid where flow is reasonable and coordinates are in bounds
        valid = (
            (flow_mag < self.flow_threshold) &
            (src_x >= 0) & (src_x < w - 1) &
            (src_y >= 0) & (src_y < h - 1)
        )

        # Remap to get chroma from previous frame
        prev_a = cv2.remap(prev_lab[:, :, 1], src_x, src_y, cv2.INTER_LINEAR)
        prev_b = cv2.remap(prev_lab[:, :, 2], src_x, src_y, cv2.INTER_LINEAR)

        return prev_a, prev_b, valid

    def stabilize_sequence(
        self,
        frames: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Stabilize chroma for a sequence of frames.

        Args:
            frames: List of BGR frames

        Returns:
            List of chroma-stabilized BGR frames
        """
        if len(frames) < 2:
            return frames

        results = []

        # Convert first frame, use as-is (no previous reference)
        prev_bgr = frames[0]
        prev_lab = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        results.append(prev_bgr)

        # EMA state for chroma channels
        ema_a = prev_lab[:, :, 1].copy()
        ema_b = prev_lab[:, :, 2].copy()

        for i in range(1, len(frames)):
            curr_bgr = frames[i]
            curr_lab = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

            # Compute flow from previous to current
            flow = self._compute_flow(prev_bgr, curr_bgr)

            # Get chroma from previous frame at corresponding locations
            prev_a_warped, prev_b_warped, valid = self._get_chroma_from_correspondence(
                prev_lab, flow
            )

            # Update EMA for valid pixels
            # For invalid pixels (scene change, occlusion), use current frame's chroma
            curr_a = curr_lab[:, :, 1]
            curr_b = curr_lab[:, :, 2]

            # Warp EMA state using flow (so EMA follows objects)
            h, w = curr_lab.shape[:2]
            y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            src_x = (x_coords + flow[:, :, 0]).astype(np.float32)
            src_y = (y_coords + flow[:, :, 1]).astype(np.float32)

            ema_a_warped = cv2.remap(ema_a, src_x, src_y, cv2.INTER_LINEAR)
            ema_b_warped = cv2.remap(ema_b, src_x, src_y, cv2.INTER_LINEAR)

            # Apply EMA update where valid
            new_ema_a = np.where(
                valid,
                self.ema_alpha * curr_a + (1 - self.ema_alpha) * ema_a_warped,
                curr_a  # Reset EMA for invalid regions
            )
            new_ema_b = np.where(
                valid,
                self.ema_alpha * curr_b + (1 - self.ema_alpha) * ema_b_warped,
                curr_b
            )

            # Build output: original L channel + smoothed A/B
            out_lab = curr_lab.copy()
            out_lab[:, :, 1] = new_ema_a
            out_lab[:, :, 2] = new_ema_b

            # Convert back to BGR
            out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
            results.append(out_bgr)

            # Update state for next iteration
            prev_bgr = curr_bgr
            prev_lab = curr_lab
            ema_a = new_ema_a
            ema_b = new_ema_b

        return results

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
        chunk_size: int = 100,
    ) -> int:
        """Process frames from directory with chroma stabilization.

        Args:
            input_dir: Directory containing input frames
            output_dir: Directory to save stabilized frames
            pattern: Glob pattern for frame files
            chunk_size: Frames to process at once (memory management)

        Returns:
            Number of frames processed
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        frame_files = sorted(input_dir.glob(pattern))
        if not frame_files:
            logger.error(f"No frames found matching {pattern} in {input_dir}")
            return 0

        total_frames = len(frame_files)
        logger.info(f"Applying chroma stabilization to {total_frames} frames...")
        logger.info(f"EMA alpha: {self.ema_alpha}, flow threshold: {self.flow_threshold}")

        # Check for already processed frames
        existing = set(f.name for f in output_dir.glob(pattern))
        if existing:
            logger.info(f"Frames already done: {len(existing)}")

        # We need to process sequentially for EMA state
        # But we can skip already-done frames at the START only
        # Once we hit an unprocessed frame, we must process all remaining
        start_idx = 0
        for i, f in enumerate(frame_files):
            if f.name not in existing:
                start_idx = max(0, i - 1)  # Need previous frame for flow
                break
        else:
            logger.info("All frames already processed")
            return total_frames

        if start_idx > 0:
            logger.info(f"Resuming from frame {start_idx}")

        # Initialize EMA state from the frame before start_idx
        if start_idx > 0:
            init_frame = cv2.imread(str(frame_files[start_idx]))
            if init_frame is not None:
                init_lab = cv2.cvtColor(init_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
                self._ema_a = init_lab[:, :, 1].copy()
                self._ema_b = init_lab[:, :, 2].copy()
                self._prev_bgr = init_frame
                self._prev_lab = init_lab

        processed = len(existing)
        pbar = tqdm(total=total_frames, initial=processed, desc="Chroma stabilization")

        # Process in chunks for memory efficiency
        frames_to_process = frame_files[start_idx:]

        for chunk_start in range(0, len(frames_to_process), chunk_size):
            chunk_files = frames_to_process[chunk_start:chunk_start + chunk_size]

            # Load chunk
            chunk_frames = []
            for fp in chunk_files:
                frame = cv2.imread(str(fp))
                if frame is not None:
                    chunk_frames.append((fp, frame))

            if not chunk_frames:
                continue

            # Process chunk
            for i, (fp, curr_bgr) in enumerate(chunk_frames):
                output_path = output_dir / fp.name

                # Skip if already exists
                if fp.name in existing:
                    pbar.update(1)
                    continue

                # First frame in entire sequence - just copy
                if not hasattr(self, '_prev_bgr') or self._prev_bgr is None:
                    self._prev_bgr = curr_bgr
                    self._prev_lab = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                    self._ema_a = self._prev_lab[:, :, 1].copy()
                    self._ema_b = self._prev_lab[:, :, 2].copy()
                    cv2.imwrite(str(output_path), curr_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    processed += 1
                    pbar.update(1)
                    continue

                curr_lab = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

                # Compute flow
                flow = self._compute_flow(self._prev_bgr, curr_bgr)

                # Get validity mask
                h, w = curr_lab.shape[:2]
                flow_mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
                y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
                src_x = (x_coords + flow[:, :, 0]).astype(np.float32)
                src_y = (y_coords + flow[:, :, 1]).astype(np.float32)

                valid = (
                    (flow_mag < self.flow_threshold) &
                    (src_x >= 0) & (src_x < w - 1) &
                    (src_y >= 0) & (src_y < h - 1)
                )

                # Warp EMA state
                ema_a_warped = cv2.remap(self._ema_a, src_x, src_y, cv2.INTER_LINEAR)
                ema_b_warped = cv2.remap(self._ema_b, src_x, src_y, cv2.INTER_LINEAR)

                # Handle NaN from remap (out of bounds)
                ema_a_warped = np.nan_to_num(ema_a_warped, nan=curr_lab[:, :, 1])
                ema_b_warped = np.nan_to_num(ema_b_warped, nan=curr_lab[:, :, 2])

                # Apply EMA
                curr_a = curr_lab[:, :, 1]
                curr_b = curr_lab[:, :, 2]

                new_ema_a = np.where(
                    valid,
                    self.ema_alpha * curr_a + (1 - self.ema_alpha) * ema_a_warped,
                    curr_a
                )
                new_ema_b = np.where(
                    valid,
                    self.ema_alpha * curr_b + (1 - self.ema_alpha) * ema_b_warped,
                    curr_b
                )

                # Build output
                out_lab = curr_lab.copy()
                out_lab[:, :, 1] = new_ema_a
                out_lab[:, :, 2] = new_ema_b
                out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
                out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)

                # Save
                cv2.imwrite(str(output_path), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

                # Update state
                self._prev_bgr = curr_bgr
                self._prev_lab = curr_lab
                self._ema_a = new_ema_a
                self._ema_b = new_ema_b

                processed += 1
                pbar.update(1)

            # Clear GPU cache
            torch.cuda.empty_cache()

        pbar.close()
        logger.info(f"Stabilized {processed} frames")
        return processed


class ChromaStabilization:
    """Unified interface for chroma stabilization."""

    def __init__(
        self,
        ema_alpha: float = 0.3,
        flow_threshold: float = 50.0,
    ):
        """Initialize chroma stabilization.

        Args:
            ema_alpha: EMA smoothing factor (0-1). Lower = more smoothing.
            flow_threshold: Max flow magnitude to trust.
        """
        self.processor = ChromaStabilizer(
            ema_alpha=ema_alpha,
            flow_threshold=flow_threshold,
        )

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
    ) -> int:
        """Process frames with chroma stabilization."""
        return self.processor.process_frames(input_dir, output_dir, pattern)
