"""Real-ESRGAN Model wrapper for inference.

Supports the anime video model (realesr-animevideov3) which has
better temporal stability for video upscaling.
"""

import os
import logging
import urllib.request
import numpy as np
import cv2
import torch

from .rrdbnet import RRDBNet, SRVGGNetCompact

logger = logging.getLogger(__name__)

# Model download URLs
MODEL_URLS = {
    'realesr-animevideov3': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth',
    'realesrgan-x4plus': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    'realesrgan-x4plus-anime': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth',
}

# Model configurations
MODEL_CONFIGS = {
    'realesr-animevideov3': {
        'arch': 'SRVGGNetCompact',  # VGG-style compact network
        'num_in_ch': 3,
        'num_out_ch': 3,
        'num_feat': 64,
        'num_conv': 16,  # 16 conv+prelu pairs
        'scale': 4,
    },
    'realesrgan-x4plus': {
        'arch': 'RRDBNet',
        'num_in_ch': 3,
        'num_out_ch': 3,
        'num_feat': 64,
        'num_block': 23,
        'num_grow_ch': 32,
        'scale': 4,
    },
    'realesrgan-x4plus-anime': {
        'arch': 'RRDBNet',
        'num_in_ch': 3,
        'num_out_ch': 3,
        'num_feat': 64,
        'num_block': 6,
        'num_grow_ch': 32,
        'scale': 4,
    },
}


class RealESRGANModel:
    """Real-ESRGAN model for image/video super-resolution.

    The 'realesr-animevideov3' model is specifically designed for video
    with better temporal stability.
    """

    def __init__(
        self,
        model_name: str = 'realesr-animevideov3',
        device: str = None,
        half: bool = True,
        tile: int = 0,
        tile_pad: int = 10,
        pre_pad: int = 10,
        models_dir: str = None,
    ):
        """Initialize Real-ESRGAN model.

        Args:
            model_name: Model variant to use
            device: Device to run on ('cuda' or 'cpu')
            half: Use half precision (FP16)
            tile: Tile size for processing (0 = no tiling)
            tile_pad: Padding for tiles
            pre_pad: Pre-padding to avoid border artifacts
            models_dir: Directory to store model weights
        """
        self.model_name = model_name
        self.tile = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad

        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.half = half and self.device.type == 'cuda'

        # Models directory
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 'models')
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)

        # Get model config
        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_CONFIGS.keys())}")

        config = MODEL_CONFIGS[model_name]
        self.scale = config['scale']

        # Build model based on architecture type
        arch = config.get('arch', 'RRDBNet')
        if arch == 'SRVGGNetCompact':
            self.model = SRVGGNetCompact(
                num_in_ch=config['num_in_ch'],
                num_out_ch=config['num_out_ch'],
                num_feat=config['num_feat'],
                num_conv=config['num_conv'],
                upscale=config['scale'],
            )
        else:
            self.model = RRDBNet(
                num_in_ch=config['num_in_ch'],
                num_out_ch=config['num_out_ch'],
                num_feat=config['num_feat'],
                num_block=config['num_block'],
                num_grow_ch=config['num_grow_ch'],
                scale=config['scale'],
            )

        # Load weights
        self._load_weights()

        self.model.eval()
        self.model = self.model.to(self.device)
        if self.half:
            self.model = self.model.half()

        logger.info(f"Real-ESRGAN '{model_name}' loaded on {self.device} (half={self.half})")

    def _download_weights(self, url: str, filename: str) -> str:
        """Download model weights if not present."""
        filepath = os.path.join(self.models_dir, filename)

        if os.path.exists(filepath):
            return filepath

        logger.info(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            logger.info(f"Downloaded to {filepath}")
        except Exception as e:
            raise RuntimeError(f"Failed to download {url}: {e}")

        return filepath

    def _load_weights(self):
        """Load pretrained weights."""
        url = MODEL_URLS.get(self.model_name)
        if url is None:
            raise ValueError(f"No URL for model: {self.model_name}")

        filename = os.path.basename(url)
        filepath = self._download_weights(url, filename)

        # Load checkpoint
        loadnet = torch.load(filepath, map_location='cpu', weights_only=True)

        # Handle different checkpoint formats
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
        elif 'params' in loadnet:
            keyname = 'params'
        else:
            keyname = None

        if keyname:
            self.model.load_state_dict(loadnet[keyname], strict=True)
        else:
            self.model.load_state_dict(loadnet, strict=True)

    @torch.inference_mode()
    def enhance(self, img: np.ndarray) -> np.ndarray:
        """Enhance a single image.

        Args:
            img: Input BGR image (H, W, C), uint8

        Returns:
            Enhanced BGR image (H*scale, W*scale, C), uint8
        """
        # Convert to RGB float tensor
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        img = img.to(self.device, non_blocking=True)

        if self.half:
            img = img.half()

        # Pre-pad to avoid border artifacts
        if self.pre_pad > 0:
            img = F.pad(img, (self.pre_pad, self.pre_pad, self.pre_pad, self.pre_pad), mode='reflect')

        # Process with or without tiling
        if self.tile > 0:
            output = self._tile_process(img)
        else:
            output = self.model(img)

        # Remove pre-padding
        if self.pre_pad > 0:
            output = output[:, :, self.pre_pad * self.scale:-self.pre_pad * self.scale,
                           self.pre_pad * self.scale:-self.pre_pad * self.scale]

        # Convert back to numpy BGR
        output = output.squeeze(0).float().clamp(0, 1).cpu().numpy()
        output = (output.transpose(1, 2, 0) * 255).astype(np.uint8)
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        return output

    @torch.inference_mode()
    def enhance_batch(self, imgs: list, batch_size: int = 4) -> list:
        """Enhance multiple images in batches for better GPU utilization.

        Args:
            imgs: List of input BGR images (H, W, C), uint8
            batch_size: Number of images to process simultaneously

        Returns:
            List of enhanced BGR images (H*scale, W*scale, C), uint8
        """
        if not imgs:
            return []

        results = []

        for i in range(0, len(imgs), batch_size):
            batch_imgs = imgs[i:i + batch_size]

            # Convert batch to tensor
            tensors = []
            for img in batch_imgs:
                t = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                t = torch.from_numpy(t).permute(2, 0, 1)
                tensors.append(t)

            batch = torch.stack(tensors, dim=0)  # (B, C, H, W)
            batch = batch.to(self.device, non_blocking=True)

            if self.half:
                batch = batch.half()

            # Pre-pad
            if self.pre_pad > 0:
                batch = F.pad(batch, (self.pre_pad, self.pre_pad, self.pre_pad, self.pre_pad), mode='reflect')

            # Process batch (no tiling for batched processing)
            output = self.model(batch)

            # Remove pre-padding
            if self.pre_pad > 0:
                output = output[:, :, self.pre_pad * self.scale:-self.pre_pad * self.scale,
                               self.pre_pad * self.scale:-self.pre_pad * self.scale]

            # Convert back to numpy BGR
            output = output.float().clamp(0, 1).cpu().numpy()

            for j in range(output.shape[0]):
                out_img = (output[j].transpose(1, 2, 0) * 255).astype(np.uint8)
                out_img = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
                results.append(out_img)

        return results

    def _tile_process(self, img: torch.Tensor) -> torch.Tensor:
        """Process image in tiles to save VRAM.

        Args:
            img: Input tensor (1, C, H, W)

        Returns:
            Output tensor (1, C, H*scale, W*scale)
        """
        batch, channel, height, width = img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output = img.new_zeros((batch, channel, output_height, output_width))

        tiles_x = (width + self.tile - 1) // self.tile
        tiles_y = (height + self.tile - 1) // self.tile

        for y in range(tiles_y):
            for x in range(tiles_x):
                # Input tile bounds
                x1 = x * self.tile
                x2 = min(x1 + self.tile, width)
                y1 = y * self.tile
                y2 = min(y1 + self.tile, height)

                # Add padding
                x1_pad = max(x1 - self.tile_pad, 0)
                x2_pad = min(x2 + self.tile_pad, width)
                y1_pad = max(y1 - self.tile_pad, 0)
                y2_pad = min(y2 + self.tile_pad, height)

                # Process tile
                tile = img[:, :, y1_pad:y2_pad, x1_pad:x2_pad]
                tile_out = self.model(tile)

                # Output tile bounds (after scaling)
                ox1 = x1 * self.scale
                ox2 = x2 * self.scale
                oy1 = y1 * self.scale
                oy2 = y2 * self.scale

                # Remove padding from output
                ox1_pad = (x1 - x1_pad) * self.scale
                ox2_pad = ox1_pad + (x2 - x1) * self.scale
                oy1_pad = (y1 - y1_pad) * self.scale
                oy2_pad = oy1_pad + (y2 - y1) * self.scale

                output[:, :, oy1:oy2, ox1:ox2] = tile_out[:, :, oy1_pad:oy2_pad, ox1_pad:ox2_pad]

        return output


# Import F for padding
import torch.nn.functional as F
