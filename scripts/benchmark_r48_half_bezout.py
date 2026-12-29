"""Native replay of matched monic and fresh variable-leading seeded charts."""
import json,random,itertools,tempfile,subprocess,time
from pathlib import Path
from axiom_gtc.r46_half_bezout import *
from scripts.benchmark_r46_half_bezout import cases,stream,native,OP,ROOT

def main():
 inputs,refs,meta=cases(64,460126);m=35;L=layout(m,True,True,True);opt=dict(interpolated=True,compact=True,defer_cleanup=True,recursive_credit=True)
 result={}
 with tempfile.TemporaryDirectory() as d:
  tmp=Path(d);exe=tmp/'native';subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'scripts/r46_bezout_native_replay.cpp'),'-o',str(exe)],check=True)
  for projective in (False,True):
   xs=[];ys=[];gcds=[];r=random.Random(484470)
   for x,(p,q) in zip(inputs,refs):
    D=read_words(x,range(m))+[1];N=read_words(x,range(m,2*m))
    scale=r.randrange(1,4096) if projective else 1;seed=r.randrange(1,4096) if projective else 1
    D=[F.mul(v,scale) for v in D];p,q,_=bezout_reference(D,projective);a,b=split_locator(D,projective)
    A,B=a,b
    while len(B)>1:_,R=pdiv(A,B);A,B=B,R
    g=B[0];gcds.append(g)
    p=[F.mul(v,seed) for v in p];q=[F.mul(v,seed) for v in q]
    assert trim(padd(pmul(a,p),pmul(b,q)))==[seed]
    xs.append(sum(v<<(12*i) for i,v in enumerate(D[:-1]+N))|((scale<<(12*L.first_aux))|(seed<<(12*L.base_one)) if projective else 0))
    ys.append((p,q))
   opts=dict(opt,projective=projective,borrowed_base=projective);b=Emitter();path=tmp/'gates'
   def gen():
    yield from gates(m,b,**opts)
    yield 'CZ',(12*L.p[0],12*L.q[-1]+1),()
    yield 'CZ',(12*m+3,12*L.g+2),()
    yield from gates(m,b,True,**opts)
   want=sum((((p[0]&1)&((q[-1]>>1)&1))^(((x>>(12*m+3))&1)&((g>>2)&1)))<<i for i,(x,(p,q),g) in enumerate(zip(xs,ys,gcds)))
   t=time.monotonic();cnt,digest=stream(path,gen());z,replay=native(exe,path,xs,L.width,49,tmp)
   assert z==xs and replay['phase_mask']==want and replay['counts']==[cnt.get(o,0) for o in OP] and not b.bezout_debts
   row=dict(width=L.width,combined=cnt,total_CCX=cnt['CCX'],combined_sha256=digest,phase_errors=0,restoration_errors=0,expected_phase_mask=hex(want),elapsed_s=time.monotonic()-t)
   result['projective_borrowed' if projective else 'matched_monic']=row;print(row,flush=True)
 Path('benchmarks/r48/half-bezout.json').write_text(json.dumps(dict(scope='paired generic Bezout chart, with actual diagonal markers; projective variant retains seed implicitly; not normalized evaluator',cases=64,**meta,results=result),indent=2)+'\n')
if __name__=='__main__':main()
