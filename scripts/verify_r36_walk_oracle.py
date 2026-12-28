"""Logical coherent-oracle cost census and independent reversible emulation."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from axiom_gtc.r36_walk import BlockOracle,DenseWalk,logical_oracle_resources,reversible_count_membership,padded_coin_walk_step
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',type=Path,default=ROOT/'docs/evidence/r36_walk/protocol.json');p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.protocol.read_bytes();protocol=json.loads(raw);rows=[]
    # These are verification anchors, not sampled evidence of orbit invariance.
    for c in protocol['cases']:
        o=BlockOracle(tuple(c['groups']),c['anchor'],frozenset(map(tuple,c['marked'])));rng=np.random.default_rng(20261230+o.n);checks=0
        vals=range(o.vertices) if o.n<=14 else [0,o.vertices-1,o.anchor]+[int.from_bytes(rng.bytes(8),'little')%o.vertices for _ in range(512)]
        # Include canonical marked-cell representatives even when the tail of
        # the random distribution would almost surely miss them.
        extra=[]
        for cell in o.marked:
            offset=0;x=0
            for g,w in zip(o.groups,cell):x|=((1<<w)-1)<<offset;offset+=g
            extra.append(x^o.anchor)
        for v in [*vals,*extra]:
            assert reversible_count_membership(o,v)==o.contains(v);checks+=1
        cost=logical_oracle_resources(o);err=None;leak=None;steps=0
        if o.n<=10:
            d=DenseWalk(o);nc=1<<cost['coin_qubits'];state=np.zeros((o.vertices,nc),complex);state[:,:o.n]=rng.normal(size=(o.vertices,o.n))+1j*rng.normal(size=(o.vertices,o.n));state/=np.linalg.norm(state);err=leak=0.
            for _ in range(5):
                full=d.step(state[:,:o.n]);state=padded_coin_walk_step(o,state);err=max(err,float(np.max(abs(state[:,:o.n]-full))));leak=max(leak,float(np.max(abs(state[:,o.n:]),initial=0)));steps+=1
            assert err<1e-12 and leak<1e-12
        rows.append({'id':c['id'],'reversible_membership_checks':checks,'all_vertices_checked':o.n<=14,'all_checks_passed':True,
                     'padded_gate_algebra_steps':steps,'max_padded_amplitude_error':err,'max_invalid_coin_amplitude':leak,'logical_cost':cost})
    out={'scope':'Bit-level reversible counter compute/uncompute emulation and independent padded coin-register gate algebra. Cost census in logical multi-controlled gates; no elementary native gate cost or hardware claim.',
         'protocol_sha256':hashlib.sha256(raw).hexdigest(),'implementation_sha256':hashlib.sha256((ROOT/'src/axiom_gtc/r36_walk.py').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('membership checks',sum(r['reversible_membership_checks'] for r in rows),'algebra steps',sum(r['padded_gate_algebra_steps'] for r in rows),'max error',max(r['max_padded_amplitude_error'] or 0 for r in rows))
if __name__=='__main__':main()
