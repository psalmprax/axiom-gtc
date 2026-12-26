"""Opt-in selected eight-site 64-data/12-logical research candidate."""
from .parity_highrate_css64 import parity_highrate_css64

ADAPTIVE_TARGET_MASK=137441055771

def parity_adaptive_css64():
    return parity_highrate_css64(ADAPTIVE_TARGET_MASK)
