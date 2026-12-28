"""Independent aggregated first-order information-theoretic lower bounds."""
from collections import Counter,defaultdict
from decimal import Decimal as D,localcontext
from pathlib import Path
import json,sys,hashlib
from axiom_gtc.streamed_information_qec import *
from axiom_gtc.noisy_flagged_css import AdaptiveFlagCircuit
from axiom_gtc.information_css_schedule import rank_exchange_information_circuit
from benchmark_streamed_qec_r11 import HOLD,RECOVERY

def verify(base,events,probes,actions,table):
    # Recompute actual syndrome/logical classes with public code methods
    # rather than relying on reverse packed labels.
    counts=Counter(e.location for e in events);bucket=Counter()
    for e in events:
        j=quotient(base.code,e.x,e.z);assert j==e.joint
        a=actions.get(e.history,'none');pr=probes.get(a);q=0 if pr is None else pr.observe(j)
        rx,rz=table.get((e.history,q),(0,0));bad=quotient(base.code,e.x^rx,e.z^rz)!=0
        bucket[e.history,q,j,e.kind,counts[e.location],a,(rx|rz).bit_count(),bad]+=1
    out=[]
    with localcontext() as ctx:
        ctx.prec=60
        for p,r in zip(HOLD,RECOVERY):
            p={k:D(str(v)) for k,v in p.items()};r=D(str(r))
            def survival(s):
                ret=D(1)
                for k,v in s.counts.items():ret*=(1-p[k])**v
                return ret
            p0=survival(base);sv={'none':D(1),**{a:survival(pr.schedule) for a,pr in probes.items()}}
            groups=defaultdict(lambda:defaultdict(lambda:D(0)));groups[0,0][0]=p0
            known=p0;failure=D(0)
            for (h,q,j,k,domain,a,weight,bad),count in bucket.items():
                m=p0*p[k]/(1-p[k])/domain*sv[a]*count
                groups[h,q][j]+=m
                clean=m*(1-r)**weight;known+=clean
                if bad:failure+=clean
            optimal=sum(sum(v.values())-max(v.values()) for v in groups.values())
            out.append({'any_observed_decoder_lower':str(optimal),'fixed_table_lower':str(failure),
                        'fixed_table_upper':str(failure+1-known),'known_mass':str(known),'histories':len(groups)})
    return out

def main(root,prior_path):
    c=rank_exchange_css64();prior=AdaptiveFlagCircuit(json.loads(prior_path.read_text()))
    a={h:'ZX' for h in prior.trigger};p={'ZX':Probe(prior.follow,tuple(range(52)))}
    t={(h&((1<<prior.base_bits)-1),h>>prior.base_bits):v for h,v in prior._corrections.items()}
    out={'flag17':verify(prior.base,event_signatures(prior.base),p,a,t)}
    r10=rank_exchange_information_circuit(pair_fallback=False)
    pp={a:Probe(s,tuple(range(32)) if a=='Z' else tuple(range(32,52)) if a=='X' else tuple(range(52))) for a,s in r10.probes.items()}
    out['r10']=verify(r10.base,event_signatures(r10.base),pp,r10.actions,r10.table)
    for width in (13,17,20):
        model=rank_exchange_streamed_circuit(width,order2=False)
        out['stream'+str(width)]=verify(model.base,event_signatures(model.base),model.probes,model.actions,model.table)
    root.joinpath('independent-bounds.json').write_text(json.dumps({'schema':'axiom.r11.independent-information-bounds/v1','results':out,
        'semantics':'60-digit decimal aggregation; optimal lower over arbitrary observed-history recovery on no/one-base fault and clean actual probe; noisy recovery may randomize a decoder but cannot beat best class posterior; fixed table upper counts all omitted mass'},indent=2)+'\n')
    for k,v in out.items():print(k,[(float(z['any_observed_decoder_lower']),float(z['fixed_table_upper'])) for z in v],flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
