"""Full signed phase from raw syndrome, R49 direct-series normalization."""
import json,random,time,argparse
from pathlib import Path
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,simulate_lanes
from axiom_gtc.r46_synthesis import promised_reference
from axiom_gtc.r49_normalizer import generic_profile
from axiom_gtc.r49_integrated_normalizer import decoder
from scripts.benchmark_r45_projective import synd

def panel(m=35,n=64,seed=494621):
 r=random.Random(seed);xs=[];want=0;cb={i:0 for i in range(4095*12)};rows=[];attempts=0;refused={}
 while len(xs)<n:
    attempts+=1;pos=r.sample(range(4095),m);es=[r.randrange(1,4096) for _ in pos];err={F.anti[j]:v for j,v in zip(pos,es)}
    S=synd(err,m)
    try:
        out,h,c,*_=direct_error_values(S,False);assert out==err
        N,D=promised_reference(h,c);generic_profile(D)
    except ValueError as ex:refused[str(ex)]=refused.get(str(ex),0)+1;continue
    masks=[r.randrange(4096) for _ in range(4095)];lane=len(xs);want|=(sum((v&masks[j]).bit_count() for v,j in zip(es,pos))%2)<<lane
    for j,mask in enumerate(masks):
        for k in range(12):cb[12*j+k]|=((mask>>k)&1)<<lane
    xs.append(sum(v<<(i*12) for i,v in enumerate(S)));rows.append(dict(positions=pos,amplitudes=es,leading=D[-1]))
 return xs,want,cb,dict(seed=seed,attempts=attempts,refused=refused,rows=rows)

def main():
 a=argparse.ArgumentParser();a.add_argument('--m',type=int,default=35);a.add_argument('--cases',type=int,default=64);a.add_argument('--no-character',action='store_true');a.add_argument('--no-defer',action='store_true');args=a.parse_args()
 m=args.m;xs,want,cb,meta=panel(m,args.cases);b=Emitter();b.cbit=4095*12;t=time.monotonic()
 z,p,c=simulate_lanes(xs,24*m+49,decoder(m,b,character=not args.no_character,defer_cleanup=not args.no_defer),seed=494622,initial_classical=cb)
 assert z==xs and p==want
 out=dict(scope='complete generic full-weight DQI phase including exact coherent R normalization, raw masks, original error target; exceptional charts not claimed',cases=len(xs),width=24*m+49,character=not args.no_character,defer_cleanup=not args.no_defer,counts=c,phase_errors=0,restoration_errors=0,expected_phase_mask=hex(want),classical_bit_count=b.cbit,elapsed_s=time.monotonic()-t,**meta)
 Path(f'benchmarks/r49/integrated-normalizer-m{m}'+('-plain' if args.no_character else '')+('-no-defer' if args.no_defer else '')+'.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':main()
