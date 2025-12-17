"""Super Resolution using Real-ESRGAN with GPU acceleration."""

import cv2
import numpy as np
import torch
import torch.nn as nn
import logging
import os
import urllib.request

logger = logging.getLogger(__name__)


class RRDBNet(nn.Module):
    """Residual in Residual Dense Block Network for Real-ESRGAN."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)

        # RRDB blocks
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsampling
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        if scale == 8:
            self.conv_up3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        # Upsample
        feat = self.lrelu(self.conv_up1(nn.functional.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(nn.functional.interpolate(feat, scale_factor=2, mode='nearest')))
        if self.scale == 8:
            feat = self.lrelu(self.conv_up3(nn.functional.interpolate(feat, scale_factor=2, mode='nearest')))

        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class SuperResolution:
    """GPU-accelerated super resolution using Real-ESRGAN."""

    # Using x4plus model - it works for all scales, we just resize output if needed
    WEIGHTS_URL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'

    def __init__(self, config):
        self.scale_factor = config.output.scale_factor
        self.model_type = config.model.type
        self.model_scale = 4  # Model always does 4x, we resize if needed
        self.batch_size = config.processing.get('batch_size', 4)  # Process multiple frames at once

        # Setup device
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"Using GPU: {gpu_name}")
        else:
            self.device = torch.device('cpu')
            logger.info("CUDA not available, using CPU")

        # Load model
        self.model = self._load_model()

        if self.model:
            logger.info(f"Real-ESRGAN loaded ({self.scale_factor}x)")
        else:
            logger.warning("Real-ESRGAN failed to load, using bicubic fallback")

    def _download_weights(self, url, path):
        """Download weights if not present."""
        if os.path.exists(path):
            return True
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            logger.info(f"Downloading weights to {path}...")
            urllib.request.urlretrieve(url, path)
            logger.info("Download complete")
            return True
        except Exception as e:
            logger.error(f"Failed to download weights: {e}")
            return False

    def _load_model(self):
        """Load Real-ESRGAN model."""
        try:
            # Get weights path
            src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            project_root = os.path.dirname(src_dir)
            weights_path = os.path.join(project_root, 'models', 'RealESRGAN_x4plus.pth')

            # Download if needed
            if not self._download_weights(self.WEIGHTS_URL, weights_path):
                return None

            # Create model - always 4x, we resize output if different scale needed
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

            # Load weights
            loadnet = torch.load(weights_path, map_location=self.device, weights_only=True)
            if 'params_ema' in loadnet:
                model.load_state_dict(loadnet['params_ema'], strict=True)
            elif 'params' in loadnet:
                model.load_state_dict(loadnet['params'], strict=True)
            else:
                model.load_state_dict(loadnet, strict=True)

            model = model.to(self.device)
            model.eval()

            # Use half precision on GPU for speed
            if self.device.type == 'cuda':
                model = model.half()

            return model

        except Exception as e:
            logger.error(f"Failed to load Real-ESRGAN: {e}")
            import traceback
            traceback.print_exc()
            return None

    @torch.inference_mode()
    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        """Upscale a single frame using Real-ESRGAN."""
        if frame is None:
            return None
        results = self.upscale_batch([frame])
        return results[0] if results else None

    @torch.inference_mode()
    def upscale_batch(self, frames: list) -> list:
        """Upscale a batch of frames using Real-ESRGAN."""
        if not frames:
            return []

        try:
            if self.model is None:
                return [self._bicubic_upscale(f) for f in frames]

            h, w = frames[0].shape[:2]

            # Convert all frames to tensors
            tensors = []
            for frame in frames:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                img = torch.from_numpy(img).permute(2, 0, 1)
                tensors.append(img)

            # Stack into batch NCHW
            batch = torch.stack(tensors).to(self.device)

            # Half precision on GPU
            if self.device.type == 'cuda':
                batch = batch.half()

            # Inference (always 4x)
            output = self.model(batch)

            # Convert back to numpy BGR
            results = []
            for i in range(output.shape[0]):
                out = output[i].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()
                out = (out * 255).astype(np.uint8)
                out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

                # Resize if scale_factor != 4
                if self.scale_factor != 4:
                    target_h, target_w = h * self.scale_factor, w * self.scale_factor
                    out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

                results.append(out)

            return results

        except Exception as e:
            logger.error(f"Real-ESRGAN batch failed: {e}")
            return [self._bicubic_upscale(f) for f in frames]

    def _bicubic_upscale(self, frame: np.ndarray) -> np.ndarray:
        """Fallback bicubic upscaling."""
        h, w = frame.shape[:2]
        return cv2.resize(frame, (w * self.scale_factor, h * self.scale_factor),
                         interpolation=cv2.INTER_CUBIC)

    def get_output_size(self, input_height: int, input_width: int) -> tuple:
        """Get output dimensions."""
        return (input_height * self.scale_factor, input_width * self.scale_factor)
