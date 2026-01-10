"""RAFT-based temporal consistency for video super-resolution.

Uses optical flow to warp previous frames and blend with current frame,
reducing flickering and color inconsistencies between frames.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

logger = logging.getLogger(__name__)


class RAFTTemporalConsistency:
    """Temporal consistency using RAFT optical flow.

    Warps the previous output frame to align with the current frame using
    optical flow, then blends them to reduce temporal flickering.

    Computes flow at reduced resolution to fit in VRAM, then upscales.
    """

    # Max height for flow computation (RAFT memory scales quadratically)
    # 480p uses ~4GB, 720p uses ~8GB, 1080p uses ~35GB
    FLOW_MAX_HEIGHT = 480

    def __init__(self, device: str = None, blend_strength: float = 0.3):
        """Initialize RAFT model.

        Args:
            device: Device to use ('cuda' or 'cpu'). Auto-detected if None.
            blend_strength: How much to blend warped previous frame (0.0-1.0).
                           Higher = more temporal smoothing but potential ghosting.
                           Lower = less smoothing but more responsive to changes.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.blend_strength = blend_strength
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load RAFT model from torchvision."""
        try:
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

            logger.info("Loading RAFT optical flow model...")
            weights = Raft_Large_Weights.DEFAULT
            self.model = raft_large(weights=weights, progress=True)
            self.model = self.model.to(self.device)
            self.model.eval()

            # Get preprocessing transforms
            self.transforms = weights.transforms()

            logger.info(f"RAFT loaded on {self.device}")

        except Exception as e:
            logger.error(f"Failed to load RAFT: {e}")
            raise

    def _preprocess(self, frame: np.ndarray) -> torch.Tensor:
        """Convert BGR numpy frame to tensor for RAFT."""
        # BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # HWC to CHW, normalize to [0, 1]
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0).to(self.device)

    def _downsample_for_flow(self, tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Downsample tensor to fit in VRAM for flow computation.

        Args:
            tensor: Input tensor (B, C, H, W)

        Returns:
            Tuple of (downsampled tensor, scale factor)
        """
        _, _, h, w = tensor.shape
        if h <= self.FLOW_MAX_HEIGHT:
            return tensor, 1.0

        scale = self.FLOW_MAX_HEIGHT / h
        new_h = self.FLOW_MAX_HEIGHT
        new_w = int(w * scale)
        # Ensure even dimensions
        new_w = new_w - (new_w % 2)

        downsampled = F.interpolate(
            tensor, size=(new_h, new_w),
            mode='bilinear', align_corners=False
        )
        return downsampled, scale

    def _compute_flow(self, frame1: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        """Compute optical flow from frame1 to frame2.

        Downsamples to FLOW_MAX_HEIGHT for computation, then upscales flow.

        Returns flow field that warps frame1 towards frame2 at original resolution.
        """
        _, _, orig_h, orig_w = frame1.shape

        # Downsample for flow computation
        frame1_small, scale = self._downsample_for_flow(frame1)
        frame2_small, _ = self._downsample_for_flow(frame2)

        # Apply the model's transforms
        img1, img2 = self.transforms(frame1_small, frame2_small)

        with torch.no_grad():
            # RAFT returns list of flow predictions at different iterations
            # Last one is the most refined
            flow_predictions = self.model(img1, img2)
            flow = flow_predictions[-1]  # (B, 2, H, W)

        # Upscale flow to original resolution if needed
        if scale < 1.0:
            flow = F.interpolate(
                flow, size=(orig_h, orig_w),
                mode='bilinear', align_corners=False
            )
            # Scale flow values (flow is in pixels, so must scale with resolution)
            flow = flow / scale

        return flow

    def _warp_frame(self, frame: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Warp frame using optical flow.

        Args:
            frame: Frame to warp (B, C, H, W)
            flow: Optical flow field (B, 2, H, W)

        Returns:
            Warped frame (B, C, H, W)
        """
        B, C, H, W = frame.shape

        # Create base grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=self.device),
            torch.arange(W, device=self.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).float()  # (2, H, W)
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B, 2, H, W)

        # Add flow to grid
        # Flow is in pixels, need to normalize to [-1, 1] for grid_sample
        new_grid = grid + flow
        new_grid[:, 0, :, :] = 2.0 * new_grid[:, 0, :, :] / (W - 1) - 1.0
        new_grid[:, 1, :, :] = 2.0 * new_grid[:, 1, :, :] / (H - 1) - 1.0

        # Permute to (B, H, W, 2) for grid_sample
        new_grid = new_grid.permute(0, 2, 3, 1)

        # Warp
        warped = F.grid_sample(
            frame, new_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )

        return warped

    def _compute_occlusion_mask(self, flow_fwd: torch.Tensor, flow_bwd: torch.Tensor) -> torch.Tensor:
        """Compute occlusion mask using forward-backward consistency.

        Areas where forward and backward flow are inconsistent are likely occluded
        and should use the current frame instead of warped previous.

        Args:
            flow_fwd: Forward flow from prev to curr (B, 2, H, W)
            flow_bwd: Backward flow from curr to prev (B, 2, H, W)

        Returns:
            Occlusion mask (B, 1, H, W) where 1 = not occluded, 0 = occluded
        """
        # Warp backward flow using forward flow
        warped_bwd = self._warp_frame(flow_bwd, flow_fwd)

        # Forward-backward consistency check
        # If flow_fwd + warped_bwd ≈ 0, then consistent (not occluded)
        flow_diff = flow_fwd + warped_bwd
        flow_mag = torch.sqrt(flow_diff[:, 0:1] ** 2 + flow_diff[:, 1:2] ** 2)

        # Threshold for occlusion detection
        threshold = 3.0  # pixels
        mask = (flow_mag < threshold).float()

        # Smooth the mask slightly
        mask = F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1)

        return mask

    @torch.inference_mode()
    def process_frame(
        self,
        current_frame: np.ndarray,
        prev_frame: np.ndarray,
        prev_output: np.ndarray,
    ) -> np.ndarray:
        """Apply temporal consistency to a single frame.

        Args:
            current_frame: Current input frame (BGR, 1080p)
            prev_frame: Previous input frame (BGR, 1080p)
            prev_output: Previous output/processed frame (BGR, 1080p)

        Returns:
            Temporally consistent frame (BGR, 1080p)
        """
        # Convert to tensors
        curr_t = self._preprocess(current_frame)
        prev_t = self._preprocess(prev_frame)
        prev_out_t = self._preprocess(prev_output)

        # Compute forward flow (prev -> curr)
        flow_fwd = self._compute_flow(prev_t, curr_t)

        # Compute backward flow for occlusion detection
        flow_bwd = self._compute_flow(curr_t, prev_t)

        # Compute occlusion mask
        occ_mask = self._compute_occlusion_mask(flow_fwd, flow_bwd)

        # Warp previous output to current frame
        warped_prev = self._warp_frame(prev_out_t, flow_fwd)

        # Blend: use warped previous in non-occluded areas
        # In occluded areas, use current frame
        blend_mask = occ_mask * self.blend_strength

        # The current frame as tensor
        curr_out_t = self._preprocess(current_frame)

        # Blend warped previous with current
        output = warped_prev * blend_mask + curr_out_t * (1 - blend_mask)

        # Convert back to numpy BGR
        output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output = (output * 255).clip(0, 255).astype(np.uint8)
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        return output

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
    ) -> int:
        """Apply temporal consistency to a sequence of frames.

        Args:
            input_dir: Directory containing input frames
            output_dir: Directory to save processed frames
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
        logger.info(f"Applying RAFT temporal consistency to {total_frames} frames...")
        logger.info(f"Blend strength: {self.blend_strength}")

        # Check for already processed frames
        existing = set(f.name for f in output_dir.glob(pattern))

        if existing:
            logger.info(f"Frames already done: {len(existing)}")

        processed = 0
        prev_frame = None
        prev_output = None

        pbar = tqdm(total=total_frames, desc="Temporal consistency")

        for i, frame_path in enumerate(frame_files):
            output_path = output_dir / frame_path.name

            # Skip if already processed
            if frame_path.name in existing:
                # Still need to load for next iteration
                prev_frame = cv2.imread(str(frame_path))
                prev_output = cv2.imread(str(output_path))
                pbar.update(1)
                processed += 1
                continue

            # Load current frame
            current_frame = cv2.imread(str(frame_path))
            if current_frame is None:
                logger.warning(f"Could not read {frame_path}")
                continue

            if i == 0 or prev_frame is None:
                # First frame - just copy
                output_frame = current_frame
            else:
                # Apply temporal consistency
                output_frame = self.process_frame(
                    current_frame,
                    prev_frame,
                    prev_output,
                )

            # Save output
            cv2.imwrite(str(output_path), output_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Update for next iteration
            prev_frame = current_frame
            prev_output = output_frame

            processed += 1
            pbar.update(1)

            # Clear GPU cache periodically
            if processed % 100 == 0:
                torch.cuda.empty_cache()

        pbar.close()
        logger.info(f"Processed {processed} frames with temporal consistency")
        return processed


class TemporalConsistency:
    """Unified interface for temporal consistency methods."""

    def __init__(
        self,
        method: str = "raft",
        device: str = None,
        blend_strength: float = 0.3,
    ):
        """Initialize temporal consistency.

        Args:
            method: Method to use ('raft' or 'deflicker')
            device: Device to use
            blend_strength: Blend strength for RAFT method
        """
        self.method = method

        if method == "raft":
            self.processor = RAFTTemporalConsistency(
                device=device,
                blend_strength=blend_strength,
            )
        elif method == "deflicker":
            from .deflicker import Deflicker
            self.processor = Deflicker(device=device)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'raft' or 'deflicker'")

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
    ) -> int:
        """Process frames with temporal consistency."""
        return self.processor.process_frames(input_dir, output_dir, pattern)
