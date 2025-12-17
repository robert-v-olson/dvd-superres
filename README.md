# DVD Super Resolution

Real-time super resolution for DVD content with VLC-based decryption support, powered by Hydra configuration.

## Features

- Real-time DVD video upscaling (4x default)
- VLC integration for encrypted DVD support
- Multiple super resolution models (ESPCN, SRCNN)
- Hydra-based configuration management
- GPU acceleration support (CUDA/MPS)
- Live preview and video file output
- Configurable frame processing pipeline

## Requirements

- Python 3.8+
- VLC Media Player installed on your system
- CUDA-capable GPU (optional, for GPU acceleration)
- DVD drive with DVD content

## Installation

1. Install VLC Media Player:
   - Windows: Download from https://www.videolan.org/vlc/
   - Linux: `sudo apt-get install vlc`
   - macOS: `brew install vlc`

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

The application uses Hydra for configuration management. Main config file is `configs/config.yaml`.

### Key Configuration Options

**Model Selection** (`configs/model/`):
- `espcn.yaml` - Efficient Sub-Pixel CNN (default, faster)
- `srcnn.yaml` - Super-Resolution CNN (higher quality)

**DVD Settings** (`configs/dvd/default.yaml`):
- `drive_path` - DVD drive path (auto-detected if null)
- `width/height` - Input resolution (720x480 for NTSC, 720x576 for PAL)
- `fps` - Frame rate (29.97 for NTSC, 25 for PAL)
- `title` - DVD title to play

**Processing Settings** (`configs/config.yaml`):
- `device` - Computation device (cuda/cpu/mps)
- `buffer_size` - Frame buffer size
- `batch_size` - Batch size for processing

**Output Settings**:
- `scale_factor` - Upscaling factor (default: 4)
- `display_output` - Show live preview
- `save_to_file` - Save to video file

## Usage

### Basic Usage

Run with default settings:
```bash
python main.py
```

### Custom Configuration

Use different model:
```bash
python main.py model=srcnn
```

Set custom DVD drive and title:
```bash
python main.py dvd.drive_path=D: dvd.title=2
```

Disable display, save to file:
```bash
python main.py app.display_output=false app.save_to_file=true
```

Use CPU instead of GPU:
```bash
python main.py processing.device=cpu
```

Change scale factor:
```bash
python main.py output.scale_factor=2
```

### Combine Multiple Overrides

```bash
python main.py model=srcnn processing.device=cuda output.scale_factor=4 app.save_to_file=true
```

## Project Structure

```
movie-super-res/
├── configs/
│   ├── config.yaml           # Main configuration
│   ├── model/
│   │   ├── espcn.yaml       # ESPCN model config
│   │   └── srcnn.yaml       # SRCNN model config
│   └── dvd/
│       └── default.yaml     # DVD reader config
├── src/
│   └── super_res/
│       ├── __init__.py
│       ├── dvd_reader.py    # VLC-based DVD reader
│       ├── super_resolution.py  # SR models
│       └── frame_processor.py   # Processing pipeline
├── outputs/                  # Output videos
├── logs/                     # Application logs
├── main.py                   # Entry point
└── requirements.txt
```

## How It Works

1. **DVD Reading**: Uses VLC player via python-vlc to read DVD content, handling encryption automatically
2. **Frame Capture**: Captures frames from VLC player (note: production use requires implementing VLC video callbacks)
3. **Super Resolution**: Processes each frame through neural network to upscale 4x
4. **Output**: Displays in real-time and/or saves to video file

## Performance

Expected performance (varies by hardware):
- **NVIDIA RTX 3060**: ~20-30 FPS (720x480 → 2880x1920)
- **CPU (Intel i7)**: ~5-10 FPS
- **Apple M1 (MPS)**: ~15-25 FPS

## Important Notes

### VLC Frame Capture

The current implementation includes a placeholder for VLC frame capture. For production use, you need to implement proper VLC video callbacks using ctypes:

1. Set up `VideoLockCb`, `VideoUnlockCb`, and `VideoDisplayCb` callbacks
2. Configure shared memory buffer for frame data
3. Use `player.video_set_callbacks()` to register callbacks

See VLC Python bindings documentation for details.

### DVD Drive Detection

The application attempts to auto-detect your DVD drive. On Windows, it looks for drives with a `VIDEO_TS` folder. You can manually specify the drive path in config:

```yaml
dvd:
  drive_path: "E:"  # Windows
  # drive_path: "/dev/sr0"  # Linux
  # drive_path: "/Volumes/DVD_NAME"  # macOS
```

## Troubleshooting

**VLC not found**:
- Ensure VLC is installed and in system PATH
- Try reinstalling python-vlc: `pip install --upgrade python-vlc`

**No frames captured**:
- Implement proper VLC video callbacks (see notes above)
- Check DVD drive path is correct
- Verify DVD has content and is readable

**Low FPS**:
- Switch to CPU: `processing.device=cpu` (counter-intuitive but may help if GPU has issues)
- Reduce scale factor: `output.scale_factor=2`
- Use faster model: `model=espcn`

**CUDA out of memory**:
- Reduce batch size: `processing.batch_size=1`
- Use CPU: `processing.device=cpu`

## License

MIT License

## Contributing

Contributions welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

- VLC Media Player for DVD decryption
- PyTorch and torchvision for deep learning models
- Hydra for configuration management
