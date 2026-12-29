"""Matched root scan benchmark: signed branches and independent evaluations."""
from pathlib import Path
from random import Random
import json,sys,time
from axiom_gtc.r45_projective import Emitter,simulate_lanes,padd,pmul,pdiv,peval,F
from axiom_gtc.r45_measured_root import scan as baseline
from axiom_gtc.r47_additive_root import scan,choose_basis,predicted_cost

def cases(seed=470500,lanes=64):
    m,d=35,12;rng=Random(seed);inputs=[];cb={i:0 for i in range(F.order*d)};want=0;weights=[]
    for lane in range(lanes):
        # Matched full-size and all lower-weight cases (monic x padding).
        weight=35 if lane<28 else (lane-28)%36
        weights.append(weight);js=rng.sample(range(F.order),weight);xs=[F.anti[j] for j in js]
        es=[rng.randrange(1,F.size) for _ in js];masks=[rng.randrange(F.size) if lane else 0 for _ in range(F.order)]
        D=[1]
        for x in xs:D=pmul(D,[x,1])
        R=[]
        for x,e in zip(xs,es):
            q,rem=pdiv(D,[x,1]);assert not rem
            c=F.mul(e,F.inv(peval(q,x)));R=padd(R,[F.mul(c,v) for v in q])
        D=[0]*(m-weight)+D;R+=[0]*(m-len(R))
        assert len(D)==m+1 and D[-1]==1 and all(peval(D,x)==0 and peval(R,x)==e for x,e in zip(xs,es))
        inputs.append(sum(v<<(d*i) for i,v in enumerate(R+D[:-1])))
        for j,mask in enumerate(masks):
            for k in range(d):cb[d*j+k]|=((mask>>k)&1)<<lane
        want|=(sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2)<<lane
    return inputs,cb,want,weights

def main(path):
    m,d=35,12;seed=470500;inputs,cb,want,weights=cases(seed);width=2*m*d+d-1
    basis,search=choose_basis(m,d,512);optimized_basis,optimized_search=choose_basis(m,d,512,optimize_linear=True);rows=[]
    for name in ('R45-multiplicative','R47-additive-standard','R47-additive-search','R47-additive-optimized'):
        bb=Emitter();bb.cbit=F.order*d
        if name=='R45-multiplicative':g=baseline(m,d,bb)
        elif name.endswith('optimized'):g=scan(m,d,bb,optimized_basis,optimize_linear=True)
        else:g=scan(m,d,bb,tuple(1<<i for i in range(d)) if name.endswith('standard') else basis)
        now=time.monotonic();y,phase,c=simulate_lanes(inputs,width,g,seed=seed+len(rows)+1,initial_classical=cb)
        row={'name':name,'width':width,'counts':c,'seconds':time.monotonic()-now,
             'restoration_errors':sum(a!=b for a,b in zip(inputs,y)),'phase_errors':(phase^want).bit_count()}
        assert row['restoration_errors']==row['phase_errors']==0
        if name!='R45-multiplicative':
            expected=optimized_search['winner'] if name.endswith('optimized') else search['standard'] if name.endswith('standard') else search['winner']
            assert all(c.get(k,0)==v for k,v in expected.items())
        rows.append(row); print(row,flush=True)
    rec={'scope':'normalized evaluator root stage only, not whole decoder or KMB export','field_degree':d,'locator_degree_padded':m,'seed':seed,'cases':len(inputs),'weights':weights,
         'basis':basis,'basis_search':search,'optimized_basis':optimized_basis,'optimized_basis_search':optimized_search,'rows':rows,'ccx_unchanged':True,
         'warning':'The basis search minimizes gate count, not physical hardware time or logical error. No default changes.'}
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
