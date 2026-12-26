"""Exact bounded extension from physical minimum-weight X radius six to seven.

If radius-six decoding abstains, enumerate all possible one-site removals by
XORing the actual measured syndrome columns, decode each reduced syndrome,
and restore the removed bit. All candidates are verified. No actual error
mask is provided to the decoder and no radius-seven BCH root claim is made.
"""
import numpy as np
from .native_bchx import NativeBCHX,MAX_BATCH

class NativePhysicalX7(NativeBCHX):
    MAX_PENDING=16384
    MAX_FALLBACK_CHUNK=256

    def __init__(self,code,spectator_x_mask,hybrid_radius=2):
        super().__init__(code,root_start=1,radius=6,spectator_x_mask=spectator_x_mask,
                         hybrid_radius=hybrid_radius,physical_min_weight=True)
        self.max_physical_weight=7
        self._bits=np.array([1<<q for q in range(64)],dtype=np.uint64)
        self._syndrome_columns=np.array([code.syndrome(1<<q,0)[0] for q in range(64)],dtype=np.uint64)

    def _fallback(self,sy):
        if len(sy)>self.MAX_PENDING:raise ValueError("radius-seven fallback budget exceeded")
        out=np.zeros(len(sy),np.uint64);valid=np.zeros(len(sy),bool)
        for start in range(0,len(sy),self.MAX_FALLBACK_CHUNK):
            s=sy[start:start+self.MAX_FALLBACK_CHUNK]
            shifted=(s[:,None]^self._syndrome_columns[None,:]).reshape(-1)
            reps,ok=super().decode_x_batch(shifted)
            candidates=reps.reshape(-1,64)^self._bits[None,:];ok=ok.reshape(-1,64)
            for i in range(len(s)):
                # Every admitted shifted representative was independently verified
                # by NativeBCHX. Check the reconstructed original syndrome again.
                admitted=[]
                for v in candidates[i,ok[i]]:
                    v=int(v)
                    if v.bit_count()<=7 and self.code.syndrome(v,0)[0]==int(s[i]):
                        admitted.append(v)
                if admitted:
                    choice=min(admitted,key=lambda v:(v.bit_count(),v))
                    # Original radius-six route abstained, so any valid lower
                    # weight would indicate a decoder/certificate inconsistency.
                    if choice.bit_count()!=7:raise RuntimeError("radius-six minimum-weight contract mismatch")
                    out[start+i]=choice;valid[start+i]=True
        return out,valid

    def decode_x(self,syn):
        result=super().decode_x(syn)
        if result is not None:return result
        r,v=self._fallback(np.array([syn],dtype=np.uint64))
        return int(r[0]) if v[0] else None

    def decode_x_batch(self,syndromes):
        out,valid=super().decode_x_batch(syndromes)
        indexes=np.flatnonzero(~valid)
        if len(indexes):
            r,v=self._fallback(syndromes[indexes])
            out[indexes]=r;valid[indexes]=v
        return out,valid
