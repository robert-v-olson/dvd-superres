"""Super Resolution package for DVD upscaling using BasicVSR++."""

from .super_resolution import SuperResolution
from .upscale import upscale_video, extract_frames, upscale_frames, frames_to_video, mux_audio_subs

__all__ = [
    'SuperResolution',
    'upscale_video',
    'extract_frames',
    'upscale_frames',
    'frames_to_video',
    'mux_audio_subs',
]
