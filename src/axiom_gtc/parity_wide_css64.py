"""Opt-in selected six-site 64-data/12-logical CSS research candidate."""
from .parity_highrate_css64 import parity_highrate_css64

WIDE_TARGET_MASK=528411

def parity_wide_css64():
    return parity_highrate_css64(WIDE_TARGET_MASK)
