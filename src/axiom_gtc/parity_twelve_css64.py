"""Opt-in selected twelve-site 64-data/12-logical research candidate."""
from .parity_highrate_css64 import parity_highrate_css64
TWELVE_TARGET_MASK=619317511169

def parity_twelve_css64():
    return parity_highrate_css64(TWELVE_TARGET_MASK)
