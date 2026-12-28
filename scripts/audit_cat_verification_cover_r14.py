"""Small exact verification parity-cover cost audit and physical witness."""
import json,sys
from pathlib import Path
from axiom_gtc.heralded_cat_qec import *
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64

def exact_cover_lower(k):
    selected,d=verification_masks(k);cost=sum(x.bit_count()+2 for x in selected)
    n=len(d);full=(1<<n)-1;best={}
    for m in range(1,1<<k):
        w=m.bit_count()
        if w%2:continue
        cov=sum(1<<j for j,x in enumerate(d) if (x&m).bit_count()&1)
        if cov and (cov not in best or (w+2,m)<best[cov]):best[cov]=(w+2,m)
    sup=[(10**9,0)]*(full+1)
    for cov,val in best.items():sup[cov]=val
    for i in range(n):
        for cov in range(full+1):
            if not cov>>i&1 and sup[cov|1<<i]<sup[cov]:sup[cov]=sup[cov|1<<i]
    pair=min(((w+sup[full^cov][0],m,sup[full^cov][1]) for cov,(w,m) in best.items()),default=(10**9,0,0))
    cov2=[cov for cov,(w,m) in best.items() if w==4]
    triple=next(((best[a][1],best[b][1],sup[full^(a|b)][1]) for a in cov2 for b in cov2 if sup[full^(a|b)][0]==4),None)
    candidates=[(cost,selected)]
    if sup[full][0]<10**9:candidates.append((sup[full][0],(sup[full][1],)))
    if pair[0]<10**9:candidates.append((pair[0],pair[1:]))
    if triple:candidates.append((12,triple))
    opt,masks=min(candidates)
    # Any >=4 masks cost >=16. Three masks cost >=12 and cost
    # <14 requires all weight two. For this panel cost<=14 proves optimum.
    proved=opt<=12 or opt==14 and triple is None
    assert proved and all(any((m&x).bit_count()&1 for m in masks) for x in d)
    return {'cat_width':k,'greedy_masks':selected,'greedy_cost':cost,'min_cost':opt,'minimum_masks':masks,
            'single_cover_cost':None if sup[full][0]==10**9 else sup[full][0],
            'best_two_cover_cost':None if pair[0]==10**9 else pair[0],'three_weight_two_exists':bool(triple),'optimality_proved':proved}

def witness():
    c=rank_exchange_css64();k=17;un=build_batch(c,'X',(0,),k,20,verified=False);ve=build_batch(c,'X',(0,),k,20,verified=True)
    # The physical tree prefix is identical. Search a dangerous preparation
    # fault, and enforce observed rejection before any data coupling.
    r1={0}
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:r1.add(quotient(c,x,z))
    keys=location_keys(ve.accepted);reverse={v:k for k,v in location_keys(un.accepted).items()}
    for e in event_signatures(un.accepted):
        key=reverse[e.location]
        if e.kind!='cnot' or key[0]>=un.prefix_ticks or e.joint in r1 or key not in keys:continue
        r=execute_batch(ve,faults={keys[key]:e.pauli})
        if r.rejected and (r.x,r.z)==(0,0):
            old=execute_batch(un,faults={e.location:e.pauli})
            assert old.x==e.x and old.z==e.z and not old.rejected
            return {'axis':'X','check_index':0,'physical_fault':{'tick':key[0],'wires':key[2],'pauli':e.pauli},
                    'unverified_data_masks':[old.x,old.z],'unverified_physical_weight':(old.x|old.z).bit_count(),
                    'unverified_coset_outside_radius1':True,'verified_rejected':True,'verified_data_masks':[r.x,r.z],
                    'verification_history':r.history,'reject_cnots':r.cnots}
    raise AssertionError("no physical witness")

def main(path):
    out={'schema':'axiom.r14.cat-verification-cover/v1','covers':[exact_cover_lower(k) for k in (4,8,9,12,13,16,17)],'physical_witness':witness()}
    Path(path).write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main(sys.argv[1])
