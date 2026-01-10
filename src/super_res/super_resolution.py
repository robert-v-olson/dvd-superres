"""Video Super Resolution with multiple backend support.

Supports:
- Real-ESRGAN (realesr-animevideov3): Per-frame SR with better temporal stability
- BasicVSR++: Native video SR with temporal propagation
"""

import cv2
import numpy as np
import torch
import logging
import os
import urllib.request

logger = logging.getLogger(__name__)

# BasicVSR++ weights URL
BASICVSRPP_WEIGHTS_URL = "https://github.com/HolyWu/vs-basicvsrpp/releases/download/model/"


class SuperResolution:
    """GPU-accelerated video super resolution.

    Supports multiple backends:
    - 'realesrgan': Real-ESRGAN models (per-frame, better quality)
    - 'basicvsrpp': BasicVSR++ models (native video SR with temporal consistency)
    """

    # BasicVSR++ model variants
    BASICVSRPP_MODELS = {
        'basicvsrpp_reds': {
            'checkpoint': 'basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth',
            'mid_channels': 64,
            'num_blocks': 7,
            'description': 'BasicVSR++ trained on REDS dataset (general video SR)',
        },
        'basicvsrpp_vimeo_bi': {
            'checkpoint': 'basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bi_20210305-4ef437e2.pth',
            'mid_channels': 64,
            'num_blocks': 7,
            'description': 'BasicVSR++ trained on Vimeo90K with bicubic degradation',
        },
        'basicvsrpp_vimeo_bd': {
            'checkpoint': 'basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bd_20210305-ab315ab1.pth',
            'mid_channels': 64,
            'num_blocks': 7,
            'description': 'BasicVSR++ trained on Vimeo90K with blur+downsample degradation',
        },
        'basicvsrpp_ntire_vsr': {
            'checkpoint': 'basicvsr_plusplus_c128n25_ntire_vsr_20210311-1ff35292.pth',
            'mid_channels': 128,
            'num_blocks': 25,
            'description': 'Large BasicVSR++ for NTIRE VSR challenge (highest quality)',
        },
    }

    # Real-ESRGAN model variants
    REALESRGAN_MODELS = {
        'realesr-animevideov3': {
            'description': 'Real-ESRGAN video model with better temporal stability',
        },
        'realesrgan-x4plus': {
            'description': 'Real-ESRGAN general model (highest quality, more flickering)',
        },
        'realesrgan-x4plus-anime': {
            'description': 'Real-ESRGAN anime model',
        },
    }

    def __init__(self, config):
        """Initialize super resolution model.

        Args:
            config: Configuration object with model settings
        """
        self.scale_factor = config.output.scale_factor
        self.model_type = config.model.get('type', 'realesrgan')
        self.model_variant = config.model.get('variant', 'realesr-animevideov3')
        self.batch_size = config.processing.get('batch_size', 4)  # For Real-ESRGAN batching

        # Setup device
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"Using GPU: {gpu_name}")
        else:
            self.device = torch.device('cpu')
            logger.info("CUDA not available, using CPU (will be slow)")

        # Model weights directory
        self.models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
        os.makedirs(self.models_dir, exist_ok=True)

        # Load model based on type
        self.model = None
        self.backend = None
        self._use_half = False
        self.native_scale = 4

        if self.model_type == 'realesrgan' or self.model_variant in self.REALESRGAN_MODELS:
            self._load_realesrgan()
        elif self.model_type == 'basicvsrpp' or self.model_variant in self.BASICVSRPP_MODELS:
            self._load_basicvsrpp()
        else:
            logger.warning(f"Unknown model type '{self.model_type}', trying Real-ESRGAN")
            self._load_realesrgan()

        if self.model is None:
            logger.warning("Failed to load model, using bicubic fallback")

    def _load_realesrgan(self):
        """Load Real-ESRGAN model."""
        try:
            from .realesrgan import RealESRGANModel

            # Default to video model
            if self.model_variant not in self.REALESRGAN_MODELS:
                self.model_variant = 'realesr-animevideov3'

            desc = self.REALESRGAN_MODELS[self.model_variant]['description']
            logger.info(f"Loading Real-ESRGAN: {self.model_variant}")
            logger.info(f"  {desc}")

            self.model = RealESRGANModel(
                model_name=self.model_variant,
                device=str(self.device),
                half=True,
                tile=0,  # No tiling for DVD resolution
                models_dir=self.models_dir,
            )
            self.backend = 'realesrgan'
            self._use_half = self.model.half
            self.native_scale = self.model.scale

            logger.info(f"Real-ESRGAN loaded (native {self.native_scale}x, output {self.scale_factor}x)")

        except Exception as e:
            logger.error(f"Failed to load Real-ESRGAN: {e}")
            import traceback
            traceback.print_exc()
            self.model = None

    def _load_basicvsrpp(self):
        """Load BasicVSR++ model."""
        try:
            from .basicvsrpp import BasicVSRPlusPlusNet

            # Default to REDS model
            if self.model_variant not in self.BASICVSRPP_MODELS:
                self.model_variant = 'basicvsrpp_reds'

            model_config = self.BASICVSRPP_MODELS[self.model_variant]
            logger.info(f"Loading BasicVSR++: {self.model_variant}")
            logger.info(f"  {model_config['description']}")

            # Download SPyNet weights
            spynet_path = self._download_weights('spynet_20210409-c6c1bd09.pth', BASICVSRPP_WEIGHTS_URL)

            # Create model
            model = BasicVSRPlusPlusNet(
                mid_channels=model_config['mid_channels'],
                num_blocks=model_config['num_blocks'],
                spynet_pretrained=spynet_path,
            )

            # Download and load checkpoint
            ckpt_path = self._download_weights(model_config['checkpoint'], BASICVSRPP_WEIGHTS_URL)
            if ckpt_path is None:
                return

            logger.info(f"Loading weights from {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)

            # Handle different checkpoint formats
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'params' in checkpoint:
                state_dict = checkpoint['params']
            else:
                state_dict = checkpoint

            # Remove 'generator.' prefix if present
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('generator.'):
                    new_state_dict[k[10:]] = v
                else:
                    new_state_dict[k] = v

            model.load_state_dict(new_state_dict, strict=False)
            model = model.to(self.device)
            model.eval()

            # Use half precision on GPU
            if self.device.type == 'cuda':
                try:
                    model = model.half()
                    self._use_half = True
                except Exception:
                    self._use_half = False

            self.model = model
            self.backend = 'basicvsrpp'
            self.native_scale = 4

            logger.info(f"BasicVSR++ loaded (native 4x, output {self.scale_factor}x)")

        except Exception as e:
            logger.error(f"Failed to load BasicVSR++: {e}")
            import traceback
            traceback.print_exc()
            self.model = None

    def _download_weights(self, filename, base_url):
        """Download model weights if not present."""
        local_path = os.path.join(self.models_dir, filename)
        if os.path.exists(local_path):
            return local_path

        url = base_url + filename
        logger.info(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, local_path)
            logger.info(f"Downloaded to {local_path}")
            return local_path
        except Exception as e:
            logger.error(f"Failed to download weights: {e}")
            return None

    @torch.inference_mode()
    def upscale_sequence(self, frames: list) -> list:
        """Upscale a sequence of frames.

        For Real-ESRGAN: Processes each frame independently
        For BasicVSR++: Processes frames together with temporal propagation

        Args:
            frames: List of BGR numpy arrays (H, W, 3)

        Returns:
            List of upscaled BGR numpy arrays
        """
        if not frames:
            return []

        if self.model is None:
            return [self._bicubic_upscale(f) for f in frames]

        if self.backend == 'realesrgan':
            return self._upscale_realesrgan(frames, batch_size=self.batch_size)
        elif self.backend == 'basicvsrpp':
            return self._upscale_basicvsrpp(frames)
        else:
            return [self._bicubic_upscale(f) for f in frames]

    def _upscale_realesrgan(self, frames: list, batch_size: int = 4) -> list:
        """Upscale frames using Real-ESRGAN with batching.

        Args:
            frames: List of BGR frames
            batch_size: Number of frames to process in parallel (default 4)

        Returns:
            List of upscaled frames
        """
        try:
            # Use batched processing for better GPU utilization
            results = self.model.enhance_batch(frames, batch_size=batch_size)

            # Resize if scale_factor != native_scale
            if self.scale_factor != self.native_scale:
                h, w = frames[0].shape[:2]
                target_h, target_w = h * self.scale_factor, w * self.scale_factor
                results = [
                    cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    for out in results
                ]

            return results

        except Exception as e:
            logger.error(f"Real-ESRGAN batch processing failed: {e}")
            # Fallback to single-frame processing
            results = []
            for frame in frames:
                try:
                    out = self.model.enhance(frame)
                    if self.scale_factor != self.native_scale:
                        h, w = frame.shape[:2]
                        target_h, target_w = h * self.scale_factor, w * self.scale_factor
                        out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    results.append(out)
                except Exception as e2:
                    logger.error(f"Real-ESRGAN single frame failed: {e2}")
                    results.append(self._bicubic_upscale(frame))
            return results

    def _upscale_basicvsrpp(self, frames: list) -> list:
        """Upscale frames using BasicVSR++ (temporal)."""
        try:
            # Convert frames to tensor: (1, T, C, H, W)
            # Stack numpy arrays first, then convert to tensor (faster than per-frame)
            imgs = np.stack([
                cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                for f in frames
            ])  # (T, H, W, C)

            batch = torch.from_numpy(imgs).permute(0, 3, 1, 2).unsqueeze(0)  # (1, T, C, H, W)
            batch = batch.to(self.device, non_blocking=True)

            if self._use_half:
                batch = batch.half()

            # Run model
            output = self.model(batch)

            # Convert back to numpy BGR - do it all at once on GPU, then transfer
            # (1, T, C, H, W) -> (T, H, W, C)
            output = output.squeeze(0).permute(0, 2, 3, 1).float().clamp(0, 1)
            output = (output * 255).to(torch.uint8).cpu().numpy()

            # Convert RGB to BGR for each frame
            results = []
            need_resize = self.scale_factor != self.native_scale
            if need_resize:
                h, w = frames[0].shape[:2]
                target_h, target_w = h * self.scale_factor, w * self.scale_factor

            for i in range(output.shape[0]):
                out = cv2.cvtColor(output[i], cv2.COLOR_RGB2BGR)
                if need_resize:
                    out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                results.append(out)

            return results

        except Exception as e:
            logger.error(f"BasicVSR++ failed: {e}")
            import traceback
            traceback.print_exc()
            return [self._bicubic_upscale(f) for f in frames]

    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        """Upscale a single frame."""
        if frame is None:
            return None

        if self.model is None:
            return self._bicubic_upscale(frame)

        if self.backend == 'realesrgan':
            try:
                out = self.model.enhance(frame)
                if self.scale_factor != self.native_scale:
                    h, w = frame.shape[:2]
                    target_h, target_w = h * self.scale_factor, w * self.scale_factor
                    out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                return out
            except Exception as e:
                logger.error(f"Real-ESRGAN failed: {e}")
                return self._bicubic_upscale(frame)
        else:
            # BasicVSR++ needs sequence, use single frame as sequence of 1
            results = self.upscale_sequence([frame])
            return results[0] if results else self._bicubic_upscale(frame)

    def upscale_batch(self, frames: list) -> list:
        """Upscale a batch of frames."""
        return self.upscale_sequence(frames)

    def _bicubic_upscale(self, frame: np.ndarray) -> np.ndarray:
        """Fallback bicubic upscaling."""
        h, w = frame.shape[:2]
        return cv2.resize(frame, (w * self.scale_factor, h * self.scale_factor),
                          interpolation=cv2.INTER_CUBIC)

    def get_output_size(self, input_height: int, input_width: int) -> tuple:
        """Get output dimensions."""
        return (input_height * self.scale_factor, input_width * self.scale_factor)
