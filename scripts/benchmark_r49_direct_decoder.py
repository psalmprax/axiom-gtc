"""Complete generic direct-projective phase: independent full-size panels."""
import json,random,time
from pathlib import Path
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,simulate_lanes
from axiom_gtc.r46_synthesis import promised_reference
from axiom_gtc.r49_direct_projective_phase import paired_decoder
from scripts.benchmark_r45_projective import synd

BASIS=(2786,1256,658,2138,195,6,648,3593,1232,2713,2122,3561)

def panel(m=35,n=64,seed=494521):
 r=random.Random(seed);xs=[];want=0;cb={i:0 for i in range(4095*12)};rows=[];attempts=0;refused={}
 while len(xs)<n:
    attempts+=1;pos=r.sample(range(4095),m);es=[r.randrange(1,4096) for _ in pos];err={F.anti[j]:v for j,v in zip(pos,es)}
    S=synd(err,m)
    try:
        out,h,c,*_=direct_error_values(S,False);assert out==err
        N,D=promised_reference(h,c)
    except ValueError as ex:refused[str(ex)]=refused.get(str(ex),0)+1;continue
    masks=[r.randrange(4096) for _ in range(4095)];lane=len(xs);want|=(sum((v&masks[j]).bit_count() for v,j in zip(es,pos))%2)<<lane
    for j,mask in enumerate(masks):
        for k in range(12):cb[12*j+k]|=((mask>>k)&1)<<lane
    xs.append(sum(v<<(i*12) for i,v in enumerate(S)));rows.append(dict(positions=pos,amplitudes=es,leading=D[-1]))
 return xs,want,cb,dict(seed=seed,attempts=attempts,refused=refused,rows=rows)

def main():
 m=35;xs,want,cb,meta=panel(m)
 b=Emitter();b.cbit=4095*12;t=time.monotonic()
 z,p,c=simulate_lanes(xs,889,paired_decoder(m,b,BASIS),seed=494522,initial_classical=cb)
 assert z==xs and p==want
 out=dict(scope='complete generic full-weight DQI phase oracle, direct coherent denominator phase, raw runtime masks, no precomputed evaluator; not exceptional or complete competition validation',cases=64,width=889,counts=c,phase_errors=0,restoration_errors=0,expected_phase_mask=hex(want),classical_bit_count=b.cbit,elapsed_s=time.monotonic()-t,**meta)
 Path('benchmarks/r49/direct-generic-decoder.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':main()
