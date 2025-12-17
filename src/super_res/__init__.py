"""Super Resolution package for real-time DVD upscaling."""

from .dvd_reader import DVDReader
from .super_resolution import SuperResolution
from .frame_processor import FrameProcessor
from .save_processor import SaveProcessor

__all__ = ['DVDReader', 'SuperResolution', 'FrameProcessor', 'SaveProcessor']
