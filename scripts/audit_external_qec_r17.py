"""Reproduce the exact geometry and all-input syndrome certificates."""
import json
from pathlib import Path
from axiom_gtc.external_bicycle_qec import *
from axiom_gtc.sparse_geometry_qec import exact_distance_through,span_basis,reduce_word,R16_RECIPES,bicycle_code
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.information_css_schedule import event_signatures
from random import Random

def main():
    root=Path(__file__).resolve().parents[1]
    out={}
    for name in ('bb72','bb144','distance','risk','shear8','shear10'):
        if name.startswith('bb'):
            n=int(name[2:]);c,_,_=bb_reference(n)
        else:
            rec=SHEAR_RECIPES[name] if name in SHEAR_RECIPES else R16_RECIPES[name];c=bicycle_code(*rec['group'],rec['a'],rec['b']);n=c.n
        cap=6 if name=='bb144' else 8
        values={}
        for axis,stabs,checks in [('X',c.sx,c.sz),('Z',c.sz,c.sx)]:
            v=exact_distance_through(stabs,checks,c.n,cap)
            if v['witness'] is not None:
                w=v['witness'];assert not any((w&q).bit_count()&1 for q in checks) and reduce_word(w,span_basis(stabs))
            values[axis]=v
        out[name]={'data':n,'logical':c.k,'sx':c.sx,'sz':c.sz,'lx':c.lx,'lz':c.lz,'exact_distance_through':cap,'distances':values}
        print(name,[(a,v['lower'],v['upper']) for a,v in values.items()],flush=True)
    for name,base,r,certificate in [(f'bb{n}-native',*bb_native_extraction(n)) for n in (72,144)]+[
         (f'{rec}-{w}-{red}',*translation_parallel_extraction(rec,ancillas=w,redundant=red))
         for rec,w,red in [('distance',20,False),('distance',28,False),('distance',52,False),('distance',64,True),('risk',28,False),('risk',64,True),('shear8',20,False),('shear8',28,False),('shear8',52,False),('shear8',64,True)]]:
        for i in range(base.n):
            for x,z in [(1<<i,0),(0,1<<i)]:
                o=base.execute(x,z);assert(o.history,o.x,o.z)==(r(quotient(base.code,x,z)),x,z)
        ev=event_signatures(base)
        for e in Random(123).sample(ev,128):
            o=base.execute(faults={e.location:e.pauli});assert(o.history,o.x,o.z)==(e.history,e.x,e.z)
        out[name]={'ideal':certificate,'basis_replays':2*base.n,'single_fault_replays':128,'base_counts':base.counts,'ticks':len(base.ticks),'total_wires':base.max_wire}
    f=root/'docs/evidence/axiom-r17-external-qec/geometry-audit.json';f.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
