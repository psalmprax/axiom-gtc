"""Adapter from AXIOM-LOOP observed-history MAP to actual protected trajectory.

The model is constructed independently from exact predicted mechanism
signatures. The adapter exposes only the selected correction for raw history;
it does not receive actual terminal syndrome, logical residual, or fault list.
"""
from collections import OrderedDict


class PairDecoderAdapter:
    def __init__(self,circuit,model,*,max_cache=4096):
        self.code=circuit.code
        if (model.data_qubits,model.terminal_bits,model.logical_bits,model.history_bits)!=(
            circuit.n,circuit.nx+circuit.nz,2*circuit.code.k,circuit.obs_count):
            raise ValueError('observed model circuit dimensions')
        if type(max_cache) is not int or not 1<=max_cache<=65536:raise ValueError('decoder cache')
        self.model=model;self.max_cache=max_cache;self.cache=OrderedDict();self.status_counts={}

    def correction(self,history):
        if history in self.cache:self.cache.move_to_end(history);return self.cache[history]
        result=self.model.query_map(history,order=2);status=result['status']
        self.status_counts[status]=self.status_counts.get(status,0)+1
        if status in ('EXACT_TRUNCATED_MAP','CERTIFIED_TRUNCATED_MAP'):
            x,z=result['correction_x'],result['correction_z']
            self.code.mask(x);self.code.mask(z)
            a,b=self.code.syndrome(x,z);u,v=self.code.logical_masks(x,z)
            joint=(a|(b<<len(self.code.sz)))|((u|(v<<self.code.k))<<(len(self.code.sx)+len(self.code.sz)))
            if joint!=result['joint']:raise ValueError('predicted correction class mismatch')
            answer=(x,z,True)
        elif status in ('ABSTAIN','BOUNDED_STOP'):answer=(0,0,False)
        else:raise ValueError('unknown decoder status')
        self.cache[history]=answer
        if len(self.cache)>self.max_cache:self.cache.popitem(last=False)
        return answer
