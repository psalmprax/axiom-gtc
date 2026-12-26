"""Opt-in native physical X plus the existing exact packed Z ML decoder."""
from .multi_css_sector import MultiCSSSector
from .native_bchx import NativeBCHX
from .packed_z_ml import PackedZML


class NativeParityMLDecoder:
    def __init__(self,x_decoder,z_decoder):
        if not isinstance(x_decoder,NativeBCHX) or not x_decoder.physical_min_weight or not isinstance(z_decoder,PackedZML) or x_decoder.code!=z_decoder.code:
            raise ValueError("certified native physical-minweight X and matched Z code required")
        self.code=x_decoder.code;self.x_decoder=x_decoder;self.z_decoder=z_decoder

    def representative(self,syn):
        if type(syn) is not tuple or len(syn)!=2:raise ValueError("syndrome pair")
        x=self.x_decoder.decode_x(syn[0]);z=self.z_decoder.representative(syn[1])
        return None if x is None or z is None else (x,z)

    def correct(self,sector):
        if not isinstance(sector,MultiCSSSector) or sector.code!=self.code:raise ValueError("sector/code mismatch")
        syn=sector.syndrome();rep=self.representative(syn)
        if rep is None:return None
        if self.code.syndrome(*rep)!=syn:raise RuntimeError("decoder certificate mismatch")
        sector.pauli(*rep).canonicalize()
        return syn
