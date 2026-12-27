"""62 distinct dense T/TDG gadgets on six independent parity axes.
Independent exact Fourier reference from deliberately constructed generating
basis; no R15 magic chart, Gauss elimination, or path-variable solving.
"""
import random,json
from pathlib import Path
from benchmark import dense_matrix,magic_masks,parity_gadget,graph_reference,cnot_word,timer,legacy,ROOTS,add,neg,dot
from axiom_gtc.exact_quadratic_magic import QuadraticMagicSimulator
from axiom_gtc.exact_frame_simulator import Cyclo

def run(n=128,k=6,seed=15631):
 rng=random.Random(seed);h=n//2;mat,solve=dense_matrix(h,rng);basis=[a for a,_ in magic_masks(n,k,rng)];coeff=[(mask,rng.choice((1,7))) for mask in range(1,(1<<k)-1)]
 def physical(mask):
  x=0
  for i,b in enumerate(basis):
   if mask>>i&1:x^=b
  return x
 f=[ROOTS[sum(a*dot(mask,s) for mask,a in coeff)%8] for s in range(1<<k)];assert len(set(f))>2 and len({a for a in f if a in ROOTS[1::2]})>0
 exp=[]
 for t in range(1<<k):
  total=(0,0,0,0)
  for s,a in enumerate(f):total=add(total,neg(a) if dot(s,t) else a)
  exp.append((physical(t),total))
 g=[('H',i) for i in range(n)]+[('CZ',i,h+j) for i,row in enumerate(mat) for j in range(h) if row>>j&1]
 for mask,a in coeff:g+=parity_gadget(physical(mask),a,n)
 g+=[('H',i) for i in range(n)];tail=[]
 for _ in range(3*n):
  off=rng.choice((0,h));i,j=rng.sample(range(h),2);tail.append(('CX',off+i,off+j))
 g+=tail;words=[rng.getrandbits(n) for _ in range(128)];words[0]=0;ids=[cnot_word(w,tail) for w in words];expected=[Cyclo(graph_reference(w,h,exp,solve),h+k) for w in words]
 def execute():
  q=QuadraticMagicSimulator(n,g);return q,q.basis_amplitudes(ids)
 cold,(q,v),times=timer(execute);warm,v,wr=timer(lambda:q.basis_amplitudes(ids));assert v==expected
 r={'n':n,'magic_gadgets':len(coeff),'independent_magic_form_rank':k,'magic_phase_function_distinct_roots':len(set(f)),'magic_fourier_nonzero_coefficients':sum(any(a) for _,a in exp),'dense_bipartite_edges':sum(x.bit_count() for x in mat),'gates':len(g),'tail_CX':len(tail),'queries':len(ids),'exact_reference_matches':len(ids),'nonzero_amplitudes':sum(any(a.coeffs) for a in v),'normalized_max_amplitude':max(abs(complex(a))*2**h for a in v),'entanglement_min_entropy_lower_bound_bits':h-k,'scope':'final state, Parseval and operator norm bound on magic Walsh expansion','cold_s':cold,'warm_s':warm,'cold_runs':times,'warm_runs':wr,'metrics':q.metrics(),'legacy':legacy(n,g,ids,v,False,cold)};print(r,flush=True);return r
if __name__=='__main__':
 rows=[]
 for n in (128,256):
  rows.append(run(n,6,15631+n));Path(__file__).with_name('dependent-magic-receipt.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
