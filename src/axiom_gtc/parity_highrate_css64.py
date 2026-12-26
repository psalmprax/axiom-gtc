"""X-basis spectator extension of the opt-in original 64/12 CSS code."""
from .css_code_sector import parity
from .highrate_css64 import highrate_css64
from .multi_css_sector import MultiCSSCode

SPECTATOR=1<<63

def parity_highrate_css64(targets=5123):
    """Prepare spectator |+>, then CNOT spectator→active targets in mask.

    This algebraic representation transformation preserves 12 logical qubits;
    it is not itself a physical preparation or fault-tolerant gate schedule.
    No error-rate claim is attached to arbitrary choices of targets.
    """
    if type(targets) is not int or not 0<targets<SPECTATOR:
        raise ValueError("active target mask")
    c=highrate_css64()
    return MultiCSSCode(64,c.sx+(SPECTATOR|targets,),
        tuple(z|(parity(z,targets)<<63) for z in c.sz[:-1]),c.lx,
        tuple(z|(parity(z,targets)<<63) for z in c.lz))
