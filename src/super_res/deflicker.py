"""All-In-One Deflicker integration for temporal stability.

This module integrates the CVPR2023 Blind Video Deflickering method
(https://github.com/ChenyangLEI/All-In-One-Deflicker) to add temporal
stability to upscaled video frames.
"""

import logging
import subprocess
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

logger = logging.getLogger(__name__)


class InputPadder:
    """Pads images such that dimensions are divisible by 8."""

    def __init__(self, dims, mode="replicate", divisor=8):
        self.ht, self.wd = dims[-2:]
        pad_ht = (divisor - (self.ht % divisor)) % divisor
        pad_wd = (divisor - (self.wd % divisor)) % divisor
        self._pad = [0, pad_wd, 0, pad_ht]
        self.mode = mode

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode=self.mode) for x in inputs]

    def unpad(self, x):
        return x[..., : self.ht, : self.wd]


class EncoderBlock(nn.Module):
    """Encoder block matching the pretrained weights structure."""

    def __init__(self, in_channels, out_channels, name):
        super().__init__()
        # Named to match checkpoint: encoder1.enc1conv1, encoder1.enc1conv2, etc.
        # No bias in pretrained weights
        setattr(self, f'{name}conv1', nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
        setattr(self, f'{name}conv2', nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False))
        self.name = name

    def forward(self, x):
        x = F.relu(getattr(self, f'{self.name}conv1')(x))
        x = F.relu(getattr(self, f'{self.name}conv2')(x))
        return x


class DecoderBlock(nn.Module):
    """Decoder block matching the pretrained weights structure."""

    def __init__(self, in_channels, out_channels, name):
        super().__init__()
        # No bias in pretrained weights
        setattr(self, f'{name}conv1', nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
        setattr(self, f'{name}conv2', nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False))
        self.name = name

    def forward(self, x):
        x = F.relu(getattr(self, f'{self.name}conv1')(x))
        x = F.relu(getattr(self, f'{self.name}conv2')(x))
        return x


class UNet(nn.Module):
    """UNet architecture matching the All-In-One-Deflicker pretrained weights."""

    def __init__(self, in_channels=6, out_channels=3, init_features=32):
        super().__init__()
        features = init_features

        # Encoder path
        self.encoder1 = EncoderBlock(in_channels, features, 'enc1')
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = EncoderBlock(features, features * 2, 'enc2')
        self.pool2 = nn.MaxPool2d(2)
        self.encoder3 = EncoderBlock(features * 2, features * 4, 'enc3')
        self.pool3 = nn.MaxPool2d(2)
        self.encoder4 = EncoderBlock(features * 4, features * 8, 'enc4')
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = EncoderBlock(features * 8, features * 16, 'bottleneck')

        # Decoder path - upconv is Sequential with Upsample + Conv2d
        self.upconv4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(features * 16, features * 8, kernel_size=3, padding=1)
        )
        self.decoder4 = DecoderBlock(features * 16, features * 8, 'dec4')

        self.upconv3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(features * 8, features * 4, kernel_size=3, padding=1)
        )
        self.decoder3 = DecoderBlock(features * 8, features * 4, 'dec3')

        self.upconv2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(features * 4, features * 2, kernel_size=3, padding=1)
        )
        self.decoder2 = DecoderBlock(features * 4, features * 2, 'dec2')

        self.upconv1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(features * 2, features, kernel_size=3, padding=1)
        )
        self.decoder1 = DecoderBlock(features * 2, features, 'dec1')

        self.conv = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return self.conv(dec1)


class Deflicker:
    """Temporal deflickering using neural filtering.

    This uses the All-In-One Deflicker approach which processes frames
    through a neural filter network to reduce temporal flickering.
    """

    WEIGHTS_URL = "https://github.com/ChenyangLEI/cvpr2023_deflicker_public_folder/raw/main/pretrained_weights/neural_filter.pth"
    WEIGHTS_DIR = Path(__file__).parent.parent.parent / "models" / "deflicker"

    def __init__(self, device: str = None):
        """Initialize the deflicker model.

        Args:
            device: Device to use ('cuda' or 'cpu'). Auto-detected if None.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = None
        self._load_model()

    def _download_weights(self) -> Path:
        """Download pretrained weights if not present."""
        self.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        weights_path = self.WEIGHTS_DIR / "neural_filter.pth"

        if weights_path.exists():
            return weights_path

        logger.info(f"Downloading deflicker weights to {weights_path}...")

        # Try using requests if available, otherwise curl/wget
        try:
            import requests
            response = requests.get(self.WEIGHTS_URL, stream=True)
            response.raise_for_status()
            with open(weights_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
        except ImportError:
            # Fall back to curl
            curl = shutil.which("curl")
            if curl:
                subprocess.run([curl, "-L", "-o", str(weights_path), self.WEIGHTS_URL], check=True)
            else:
                raise RuntimeError(
                    "Could not download weights. Install 'requests' package or ensure curl is available."
                )

        logger.info("Deflicker weights downloaded successfully")
        return weights_path

    def _load_model(self):
        """Load the neural filter model."""
        weights_path = self._download_weights()

        self.model = UNet(in_channels=6, out_channels=3, init_features=32)
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Loaded deflicker model on {self.device}")

    def _load_frame(self, frame: np.ndarray) -> torch.Tensor:
        """Convert BGR numpy frame to normalized tensor."""
        # BGR to RGB and normalize to [0, 1]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).float() / 255.0
        # HWC to CHW and add batch dimension
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def _tensor_to_frame(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor back to BGR numpy frame."""
        # Remove batch dimension and CHW to HWC
        tensor = tensor.squeeze(0).permute(1, 2, 0)
        # Clamp and convert to uint8
        tensor = torch.clamp(tensor, 0, 1) * 255.0
        frame_rgb = tensor.cpu().numpy().astype(np.uint8)
        # RGB to BGR
        return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    def process_frames(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "frame_*.jpg",
    ) -> int:
        """Apply deflickering to a sequence of frames.

        The neural filter uses a temporally-smoothed reference (style) frame
        derived from neighboring frames to guide deflickering.

        Args:
            input_dir: Directory containing input frames
            output_dir: Directory to save deflickered frames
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
        logger.info(f"Deflickering {total_frames} frames...")

        # Check for already processed frames
        existing = set(f.name for f in output_dir.glob(pattern))
        frames_to_process = [f for f in frame_files if f.name not in existing]

        if not frames_to_process:
            logger.info("All frames already deflickered")
            return total_frames

        logger.info(f"Frames already done: {len(existing)}, remaining: {len(frames_to_process)}")

        # Build temporal window for style frames
        # We use a sliding window average for the style reference
        window_size = 5  # Frames on each side

        processed = len(existing)
        pbar = tqdm(total=total_frames, initial=processed, desc="Deflickering")

        with torch.no_grad():
            for frame_path in frames_to_process:
                frame_idx = frame_files.index(frame_path)

                # Load content frame
                content_frame = cv2.imread(str(frame_path))
                if content_frame is None:
                    continue

                content_tensor = self._load_frame(content_frame)

                # Create style frame from temporal neighbors
                style_tensor = self._compute_style_frame(
                    frame_files, frame_idx, window_size, content_tensor.shape
                )

                # Pad for network
                padder = InputPadder(content_tensor.shape)
                content_padded, style_padded = padder.pad(content_tensor, style_tensor)

                # Apply neural filter
                output = self.model(torch.cat([content_padded, style_padded], dim=1))
                output = padder.unpad(output)

                # Convert back to frame and save
                output_frame = self._tensor_to_frame(output)
                output_path = output_dir / frame_path.name
                cv2.imwrite(str(output_path), output_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                processed += 1
                pbar.update(1)

                # Clear cache periodically
                if processed % 100 == 0:
                    torch.cuda.empty_cache()

        pbar.close()
        logger.info(f"Deflickered {processed} frames")
        return processed

    def _compute_style_frame(
        self,
        frame_files: list,
        current_idx: int,
        window_size: int,
        target_shape: tuple,
    ) -> torch.Tensor:
        """Compute temporally-averaged style frame.

        Args:
            frame_files: List of all frame paths
            current_idx: Index of current frame
            window_size: Number of frames on each side to average
            target_shape: Expected tensor shape

        Returns:
            Averaged style tensor
        """
        total = len(frame_files)
        start_idx = max(0, current_idx - window_size)
        end_idx = min(total, current_idx + window_size + 1)

        # Collect neighbor frames
        tensors = []
        for idx in range(start_idx, end_idx):
            if idx == current_idx:
                continue
            frame = cv2.imread(str(frame_files[idx]))
            if frame is not None:
                tensors.append(self._load_frame(frame))

        if not tensors:
            # Fall back to current frame
            frame = cv2.imread(str(frame_files[current_idx]))
            return self._load_frame(frame)

        # Average the tensors
        stacked = torch.stack(tensors, dim=0)
        return stacked.mean(dim=0)
