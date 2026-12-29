"""Original Kickmix scan from host-normalized syndrome-derived inputs."""
import argparse,json,random
from pathlib import Path
import kickmix as km
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,node_chart,peval
from axiom_gtc.r46_synthesis import promised_reference
from axiom_gtc.r48_projective_root import scan
from axiom_gtc.r48_joint_normalization import joint,transformed_mask
from scripts.benchmark_r45_projective import synd
from scripts.benchmark_r46_kickmix_bridge import run,sha

def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 rng=random.Random(484924);m=35;U,_=node_chart(m);u=[peval(U,x) for x in F.anti[:4095]];xs=[];want=0;cb={i:0 for i in range(4095*12)};rows=[];attempts=0
 while len(xs)<64:
  attempts+=1;pos=rng.sample(range(4095),m);es=[rng.randrange(1,4096) for _ in pos];err={F.anti[j]:v for j,v in zip(pos,es)}
  try:
   out,h,c,*_=direct_error_values(synd(err,m),False);assert out==err
   N,D=promised_reference(h,c)
  except ValueError:continue
  R,_=joint(N,D);R+=[0]*(m-len(R));assert len(D)==m+1
  masks=[rng.randrange(4096) for _ in range(4095)];lane=len(xs);want|=(sum((v&masks[j]).bit_count() for v,j in zip(es,pos))%2)<<lane
  for j,mask in enumerate(masks):
   v=transformed_mask(F.anti[j],mask,u[j])
   for k in range(12):cb[12*j+k]|=((v>>k)&1)<<lane
  xs.append(sum(v<<(12*i) for i,v in enumerate(R+D)));rows.append(dict(positions=pos,amplitudes=es,leading=D[-1]))
 basis=(2786,1256,658,2138,195,6,648,3593,1232,2713,2122,3561)
 b=Emitter();b.cbit=4095*12
 receipt=run(args.out,'r48-projective-root',scan(m,12,b,basis=basis,optimize_linear=True),863,'direct',xs,xs,want,cb,seed=484925)
 receipt.update(scope='actual runtime mask phase on host-normalized syndrome-derived projective locator/evaluator; not coherent evaluator normalization or full decoder',kickmix_sha256=sha(km.__file__),panel_seed=484924,attempts=attempts,rows=rows)
 Path('benchmarks/r48/kickmix-projective-root.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
