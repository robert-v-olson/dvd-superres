"""Super Resolution models for upscaling DVD frames using OpenCV DNN."""

import cv2
import numpy as np
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


class SuperResolution:
    """Super Resolution processor using OpenCV's optimized DNN models."""

    def __init__(self, config):
        """
        Initialize Super Resolution model.

        Args:
            config: Hydra configuration object
        """
        self.config = config
        self.scale_factor = config.output.scale_factor
        self.model_type = config.model.type

        # Get model path
        self.model_path = self._get_model_path()

        logger.info(f"Initializing {self.model_type} model (scale: {self.scale_factor}x)")

        # Load model using OpenCV's dnn_superres
        self.sr = None
        self._load_model()

        logger.info("Super Resolution model loaded successfully")

    def _get_model_path(self) -> str:
        """Get path to the pretrained model file."""
        # Get the project root directory
        src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        project_root = os.path.dirname(src_dir)
        models_dir = os.path.join(project_root, "models")

        # Map model type to filename
        model_files = {
            'fsrcnn': f'FSRCNN_x{self.scale_factor}.pb',
            'fsrcnn_small': f'FSRCNN-small_x{self.scale_factor}.pb',
            'espcn': f'ESPCN_x{self.scale_factor}.pb',
        }

        model_file = model_files.get(self.model_type, f'FSRCNN_x{self.scale_factor}.pb')
        model_path = os.path.join(models_dir, model_file)

        if not os.path.exists(model_path):
            logger.warning(f"Model file not found: {model_path}")
            # Try alternative models
            for alt_type, alt_file in model_files.items():
                alt_path = os.path.join(models_dir, alt_file)
                if os.path.exists(alt_path):
                    logger.info(f"Using alternative model: {alt_file}")
                    self.model_type = alt_type
                    return alt_path
            return None

        return model_path

    def _load_model(self):
        """Load super resolution model using OpenCV DNN."""
        try:
            # Check if dnn_superres is available
            if not hasattr(cv2, 'dnn_superres'):
                logger.error("OpenCV dnn_superres module not available. Install opencv-contrib-python.")
                self.sr = None
                return

            if self.model_path is None:
                logger.warning("No model file available, using bicubic upscaling")
                self.sr = None
                return

            # Create DNN SuperRes object
            self.sr = cv2.dnn_superres.DnnSuperResImpl_create()

            # Read the model
            self.sr.readModel(self.model_path)

            # Set the model and scale
            # Model name for OpenCV: 'fsrcnn', 'espcn', 'edsr', 'lapsrn'
            model_name = self.model_type.replace('_small', '').lower()
            self.sr.setModel(model_name, self.scale_factor)

            # Use CUDA backend if available
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                logger.info("Using CUDA backend for super resolution")
            else:
                logger.info("Using CPU backend for super resolution")

            logger.info(f"Loaded {model_name} model from {self.model_path}")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.sr = None

    def upscale_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Upscale a single frame.

        Args:
            frame: Input frame (BGR format, uint8)

        Returns:
            Upscaled frame (BGR format, uint8)
        """
        if frame is None:
            return None

        try:
            if self.sr is None:
                return self._bicubic_upscale(frame)

            # OpenCV dnn_superres handles everything - input BGR, output BGR
            result = self.sr.upsample(frame)
            return result

        except Exception as e:
            logger.error(f"Failed to upscale frame: {e}")
            return self._bicubic_upscale(frame)

    def _bicubic_upscale(self, frame: np.ndarray) -> np.ndarray:
        """
        Fallback bicubic upscaling.

        Args:
            frame: Input frame

        Returns:
            Upscaled frame
        """
        h, w = frame.shape[:2]
        new_h, new_w = h * self.scale_factor, w * self.scale_factor
        upscaled = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        return upscaled

    def get_output_size(self, input_height: int, input_width: int) -> tuple:
        """
        Get output dimensions for given input size.

        Args:
            input_height: Input frame height
            input_width: Input frame width

        Returns:
            (output_height, output_width)
        """
        return (
            input_height * self.scale_factor,
            input_width * self.scale_factor
        )
