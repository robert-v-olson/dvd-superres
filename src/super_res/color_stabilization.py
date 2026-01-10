"""Histogram-based temporal color stabilization.

Uses Scale-Time Equalization (STE) approach: temporally smooth color histograms
using Gaussian filtering, then match each frame to the smoothed reference.

This stabilizes color without warping pixels, avoiding ghosting artifacts.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class HistogramColorStabilizer:
    """Temporal color stabilization using histogram matching.

    For each frame, computes a temporally-smoothed reference histogram
    from neighboring frames, then matches the frame's histogram to that
    reference. Works in LAB color space to preserve hue while stabilizing
    luminance and color channels.
    """

    def __init__(
        self,
        window_size: int = 15,
        sigma: float = 5.0,
        strength: float = 1.0,
    ):
        """Initialize color stabilizer.

        Args:
            window_size: Number of frames on each side for temporal smoothing.
                        Total window = 2*window_size + 1 frames.
            sigma: Gaussian sigma for temporal weighting (in frames).
                   Higher = more smoothing across time.
            strength: Blend strength (0.0-1.0). 1.0 = full correction,
                     0.0 = no correction.
        """
        self.window_size = window_size
        self.sigma = sigma
        self.strength = strength

        # Precompute Gaussian weights
        self._weights = self._compute_gaussian_weights()

    def _compute_gaussian_weights(self) -> np.ndarray:
        """Compute Gaussian weights for temporal window."""
        # Create weights for window_size frames on each side + center
        total_size = 2 * self.window_size + 1
        x = np.arange(total_size) - self.window_size  # -window_size to +window_size
        weights = np.exp(-0.5 * (x / self.sigma) ** 2)
        weights /= weights.sum()  # Normalize
        return weights

    def _compute_histogram(self, frame_lab: np.ndarray, channel: int) -> np.ndarray:
        """Compute histogram for a single channel."""
        hist = cv2.calcHist([frame_lab], [channel], None, [256], [0, 256])
        return hist.flatten()

    def _compute_cdf(self, histogram: np.ndarray) -> np.ndarray:
        """Compute cumulative distribution function from histogram."""
        cdf = histogram.cumsum()
        # Normalize to [0, 255]
        cdf_normalized = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min() + 1e-8)
        return cdf_normalized.astype(np.uint8)

    def _match_histogram(
        self,
        source: np.ndarray,
        source_cdf: np.ndarray,
        reference_cdf: np.ndarray,
    ) -> np.ndarray:
        """Match source channel histogram to reference using CDF mapping."""
        # Build lookup table from source CDF to reference CDF
        lookup = np.zeros(256, dtype=np.uint8)

        ref_idx = 0
        for src_idx in range(256):
            # Find the reference value that has the closest CDF value
            while ref_idx < 255 and reference_cdf[ref_idx] < source_cdf[src_idx]:
                ref_idx += 1
            lookup[src_idx] = ref_idx

        # Apply lookup table
        return cv2.LUT(source, lookup)

    def stabilize_frame(
        self,
        current_frame: np.ndarray,
        neighbor_frames: list[np.ndarray],
        weights: np.ndarray,
    ) -> np.ndarray:
        """Stabilize a single frame using weighted neighbor histograms.

        Args:
            current_frame: Current frame (BGR)
            neighbor_frames: List of neighboring frames (BGR)
            weights: Gaussian weights for each neighbor

        Returns:
            Color-stabilized frame (BGR)
        """
        # Convert to LAB color space
        current_lab = cv2.cvtColor(current_frame, cv2.COLOR_BGR2LAB)

        # Compute weighted average histogram for each channel
        reference_hists = [np.zeros(256, dtype=np.float64) for _ in range(3)]

        for frame, weight in zip(neighbor_frames, weights):
            frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            for ch in range(3):
                hist = self._compute_histogram(frame_lab, ch)
                reference_hists[ch] += weight * hist

        # Normalize reference histograms
        for ch in range(3):
            reference_hists[ch] /= reference_hists[ch].sum() + 1e-8
            reference_hists[ch] *= current_lab.shape[0] * current_lab.shape[1]

        # Compute CDFs
        reference_cdfs = [self._compute_cdf(h) for h in reference_hists]
        current_cdfs = [
            self._compute_cdf(self._compute_histogram(current_lab, ch))
            for ch in range(3)
        ]

        # Match each channel
        result_lab = current_lab.copy()
        for ch in range(3):
            matched = self._match_histogram(
                current_lab[:, :, ch],
                current_cdfs[ch],
                reference_cdfs[ch],
            )
            # Blend with original based on strength
            if self.strength < 1.0:
                result_lab[:, :, ch] = cv2.addWeighted(
                    current_lab[:, :, ch], 1.0 - self.strength,
                    matched, self.strength,
                    0
                )
            else:
                result_lab[:, :, ch] = matched

        # Convert back to BGR
        return cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
    ) -> int:
        """Apply color stabilization to a sequence of frames.

        Args:
            input_dir: Directory containing input frames
            output_dir: Directory to save stabilized frames
            pattern: Glob pattern for frame files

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
        logger.info(f"Applying histogram color stabilization to {total_frames} frames...")
        logger.info(f"Window size: ±{self.window_size} frames, sigma: {self.sigma}, strength: {self.strength}")

        # Check for already processed frames
        existing = set(f.name for f in output_dir.glob(pattern))
        if existing:
            logger.info(f"Frames already done: {len(existing)}")

        # Load frames into memory for windowed access
        # For very long videos, we could use a sliding window cache instead
        logger.info("Loading frames for temporal processing...")

        # For memory efficiency, we process in chunks
        # Each chunk needs window_size extra frames on each side for context
        chunk_size = 1000  # Process 1000 frames at a time
        processed = 0

        pbar = tqdm(total=total_frames, desc="Color stabilization")

        for chunk_start in range(0, total_frames, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total_frames)

            # Determine range of frames to load (including context)
            load_start = max(0, chunk_start - self.window_size)
            load_end = min(total_frames, chunk_end + self.window_size)

            # Load frames for this chunk
            chunk_frames = []
            chunk_paths = frame_files[load_start:load_end]

            for fp in chunk_paths:
                frame = cv2.imread(str(fp))
                if frame is not None:
                    chunk_frames.append(frame)
                else:
                    # Use black frame as fallback
                    if chunk_frames:
                        chunk_frames.append(np.zeros_like(chunk_frames[-1]))

            # Process frames in this chunk
            for i in range(chunk_start, chunk_end):
                frame_path = frame_files[i]
                output_path = output_dir / frame_path.name

                # Skip if already processed
                if frame_path.name in existing:
                    pbar.update(1)
                    processed += 1
                    continue

                # Get index within loaded chunk
                chunk_idx = i - load_start

                # Determine neighbor range
                neighbor_start = max(0, i - self.window_size)
                neighbor_end = min(total_frames, i + self.window_size + 1)

                # Get neighbor frames from loaded chunk
                neighbor_indices = range(neighbor_start - load_start, neighbor_end - load_start)
                neighbor_frames = [chunk_frames[j] for j in neighbor_indices]

                # Compute weights for available neighbors
                # Adjust weights array to match actual neighbors
                weight_start = self.window_size - (i - neighbor_start)
                weight_end = weight_start + len(neighbor_frames)
                weights = self._weights[weight_start:weight_end]
                weights = weights / weights.sum()  # Renormalize

                # Stabilize frame
                current_frame = chunk_frames[chunk_idx]
                stabilized = self.stabilize_frame(current_frame, neighbor_frames, weights)

                # Save
                cv2.imwrite(str(output_path), stabilized, [cv2.IMWRITE_JPEG_QUALITY, 95])

                processed += 1
                pbar.update(1)

        pbar.close()
        logger.info(f"Stabilized {processed} frames")
        return processed


class ColorStabilization:
    """Unified interface for color stabilization methods."""

    def __init__(
        self,
        method: str = "histogram",
        window_size: int = 15,
        sigma: float = 5.0,
        strength: float = 1.0,
    ):
        """Initialize color stabilization.

        Args:
            method: Method to use ('histogram')
            window_size: Temporal window size (frames on each side)
            sigma: Gaussian sigma for temporal weighting
            strength: Correction strength (0.0-1.0)
        """
        self.method = method

        if method == "histogram":
            self.processor = HistogramColorStabilizer(
                window_size=window_size,
                sigma=sigma,
                strength=strength,
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'histogram'")

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
    ) -> int:
        """Process frames with color stabilization."""
        return self.processor.process_frames(input_dir, output_dir, pattern)
