"""Main entry point for DVD Super Resolution application."""

import os
import sys
import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from super_res import DVDReader, SuperResolution, FrameProcessor, SaveProcessor


def setup_logging(config: DictConfig):
    """Setup logging configuration."""
    os.makedirs(config.app.log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(config.app.log_dir, 'dvd_superres.log')),
            logging.StreamHandler()
        ]
    )


def setup_output_dirs(config: DictConfig):
    """Create output directories."""
    os.makedirs(config.app.output_dir, exist_ok=True)
    os.makedirs(config.app.log_dir, exist_ok=True)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """
    Main application entry point.

    Args:
        cfg: Hydra configuration object
    """
    # Setup
    setup_logging(cfg)
    setup_output_dirs(cfg)

    logger = logging.getLogger(__name__)
    logger.info("Starting DVD Super Resolution Application")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Check if save mode is enabled
    save_mode = cfg.get('save', {}).get('enabled', False)

    try:
        # Initialize components
        logger.info("Initializing DVD reader...")
        dvd_reader = DVDReader(cfg)

        logger.info("Initializing super resolution model...")
        super_resolution = SuperResolution(cfg)

        if save_mode:
            # Headless save mode with audio/subtitles
            logger.info("=" * 60)
            logger.info("SAVE MODE: Processing DVD to file (headless)")
            logger.info("=" * 60)

            save_processor = SaveProcessor(dvd_reader, super_resolution, cfg)
            save_processor.start()
        else:
            # Real-time display mode
            logger.info("Initializing frame processor...")
            frame_processor = FrameProcessor(dvd_reader, super_resolution, cfg)

            logger.info("=" * 60)
            logger.info("Starting real-time DVD super resolution")
            logger.info("Press 'q' or ESC to quit")
            logger.info("=" * 60)

            frame_processor.start()

        logger.info("Processing complete")

    except KeyboardInterrupt:
        logger.info("Application interrupted by user")

    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
