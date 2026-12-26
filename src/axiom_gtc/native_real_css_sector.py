"""Combine exact real-gate specialization with native atomic CSS frames."""
from .real_batched_css_sector import RealBatchedCSSSector
from .native_css_frame import NativeFrameCSSSector

class NativeRealCSSSector(RealBatchedCSSSector,NativeFrameCSSSector):
    """Real state remains float64; genuine complex unitary promotes explicitly.

    Native frame ABI handles both coefficient dtypes. MRO keeps gate semantics
    from RealBatchedCSSSector and syndrome/recovery from NativeFrameCSSSector.
    """
    pass
