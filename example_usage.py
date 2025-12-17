"""Example usage scripts for DVD Super Resolution."""

import sys
from pathlib import Path

# Example 1: Basic usage with default settings
def example_basic():
    """Run with default settings."""
    print("Example 1: Basic usage")
    print("python main.py")
    print()


# Example 2: Use different model
def example_model_selection():
    """Use SRCNN instead of ESPCN."""
    print("Example 2: Use SRCNN model")
    print("python main.py model=srcnn")
    print()


# Example 3: Save to file without display
def example_save_only():
    """Save output to file without displaying."""
    print("Example 3: Save to file (no display)")
    print("python main.py app.display_output=false app.save_to_file=true")
    print()


# Example 4: Custom DVD settings
def example_custom_dvd():
    """Use custom DVD drive and title."""
    print("Example 4: Custom DVD settings")
    print("python main.py dvd.drive_path=E: dvd.title=3 dvd.start_time=300")
    print()


# Example 5: Lower scale factor for better performance
def example_performance():
    """Use 2x scaling for better performance."""
    print("Example 5: Better performance with 2x scaling")
    print("python main.py output.scale_factor=2")
    print()


# Example 6: CPU-only mode
def example_cpu():
    """Run on CPU instead of GPU."""
    print("Example 6: CPU-only mode")
    print("python main.py processing.device=cpu")
    print()


# Example 7: PAL DVD settings
def example_pal_dvd():
    """Settings for PAL DVDs."""
    print("Example 7: PAL DVD (Europe)")
    print("python main.py dvd.capture.height=576 dvd.capture.fps=25")
    print()


# Example 8: High quality output
def example_high_quality():
    """High quality output settings."""
    print("Example 8: High quality output")
    print("python main.py model=srcnn output.scale_factor=4 app.save_to_file=true")
    print()


if __name__ == "__main__":
    print("=" * 70)
    print("DVD Super Resolution - Example Usage")
    print("=" * 70)
    print()

    example_basic()
    example_model_selection()
    example_save_only()
    example_custom_dvd()
    example_performance()
    example_cpu()
    example_pal_dvd()
    example_high_quality()

    print("=" * 70)
    print("For more options, see configs/config.yaml")
    print("=" * 70)
