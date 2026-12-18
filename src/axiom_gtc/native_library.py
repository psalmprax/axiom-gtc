"""Locate the optional installed native wheel payload."""
from pathlib import Path


def bundled_library():
    path = Path(__file__).with_name('libaxiom_gtc_native.so')
    if not path.is_file():
        raise FileNotFoundError('Install the Linux native wheel or supply an external library path')
    return path.resolve(strict=True)
