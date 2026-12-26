"""Opt-in selected ten-site 64-data/12-logical CSS research candidate."""
from .parity_highrate_css64 import parity_highrate_css64
TEN_TARGET_MASK=8865237303809

def parity_ten_css64():
    return parity_highrate_css64(TEN_TARGET_MASK)
