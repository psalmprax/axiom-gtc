"""Frozen STEM action scorer comparison on archived 180-case panel.

Extract only the hash-pinned pure functions/constant assignments from the
existing repo proof programs (no Torch needed; no modified proof rule). This
is bounded rollout without the separate persisted theorem memory, held constant
across arms. Compare typed proof terms, exact actions, costs, and negative controls.
"""
import argparse,ast,ctypes as C,functools,gzip,hashlib,itertools,json,math,random,statistics,time,types
from pathlib import Path
import numpy as np
from axiom_gtc.lifetime_pauli_readout import make_dag_plan
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'benchmarks'
HASHES={'stem_theorem_search.py':'880a0acf8203414430662053cacbe38afacc4a725457c71c3424ee29e582d974','stem_cost_ranker.py':'624edf34c76a93afa97352964280a943c550b291546a487c8d1af2dfb738a49f','stem_native_ranker.py':'ff2d90dc38c422da473a5ad22be87b3ac3cf167c5e4a9f743c6ba46b7caf2b93','stem_fast_proof_execution.py':'21875da91f098dd2f0d77875f214f0fdf1770574f211a03d53163cc3581daa50'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_pure(name,functions,constants=(),extra=None):
 p=B/name;assert sha(p)==HASHES[name],name
 ns=types.ModuleType(name[:-3]);ns.__dict__.update(dict(time=time,itertools=itertools,math=math,np=np,random=random,functools=functools,**(extra or {})))
 selected=[]
 for n in ast.parse(p.read_text()).body:
  if isinstance(n,ast.FunctionDef) and n.name in functions:selected.append(n)
  elif isinstance(n,ast.Assign):
   names={z.id for target in n.targets for z in ast.walk(target) if isinstance(z,ast.Name)}
   if names and names<=set(constants):selected.append(n)
 exec(compile(ast.Module(body=selected,type_ignores=[]),str(p),'exec'),ns.__dict__)
 assert all(hasattr(ns,n) for n in (*functions,*constants));return ns

def pure_sources():
 t=load_pure('stem_theorem_search.py',('ctor','actions','infer','check'),('I','A','O','P','Q','R','S','FALSE','ATOMS','MAX_CONTEXT','L','B','EPOCHS','DEPTH'))
 c=load_pure('stem_cost_ranker.py',('rollout','size','depth','atoms','closure','children','shape','facts','features','tier','heuristic','panel'),('TYPES',),{'t':t})
 n=load_pure('stem_native_ranker.py',('cx','ent','polynomial'))
 f=load_pure('stem_fast_proof_execution.py',('features_fast','fast_rank'),('TYPE_ROWS',),{'c':c,'t':t});return t,c,n,f
class Ranker:
 def __init__(self,path,mode,n,lib=None):
  with np.load(path,allow_pickle=False) as a:self.w={k:np.ascontiguousarray(v,dtype=np.float32) for k,v in a.items()}
  self.mode=mode;self.dim=self.w['body.0.weight'].shape[1];self.path=Path(path);self.dag=lib is not None
  p=ROOT/'native/proof_rank/bin/linux-x86_64/libproof_rank.so';assert sha(p)=='6eda9567d18a20f8607e984f31ccb8dab3a60be285624c777c8d64ee57423068'
  if mode=='hybrid':
   poly=n.polynomial(self.w['quantum.theta'],self.w['head.weight'].ravel());self.keys=tuple((x,z) for x,z,_ in poly);self.mx=np.array([v[0] for v in poly],np.uint16);self.mz=np.array([v[1] for v in poly],np.uint16);self.coef=np.array([v[2] for v in poly],np.float64)
  else:self.keys=();self.mx=np.array([],np.uint16);self.mz=self.mx;self.coef=np.array([],np.float64)
  P=C.c_void_p
  if self.dag:
   assert mode=='hybrid';self.plan=make_dag_plan(self.keys);self.ops=np.array(self.plan.operations,np.int16);self.initial=np.array(self.plan.initial_terms,np.int16);self.dll=C.CDLL(str(Path(lib).resolve()));self.fn=self.dll.proof_rank_dag;self.fn.argtypes=[C.c_size_t,C.c_int]+[P]*6+[C.c_size_t,P,C.c_size_t,C.c_size_t,C.c_int,P,P,C.c_float,P]
  else:
   self.dll=C.CDLL(str(p));self.fn=self.dll.proof_rank_forward;self.fn.argtypes=[C.c_size_t,C.c_int]+[P]*9+[C.c_size_t]+[P]*3+[C.c_float,P]
  self.fn.restype=C.c_int
 def __call__(self,x):
  x=np.ascontiguousarray(x,dtype=np.float32);assert x.ndim==2 and x.shape[1]==self.dim and 1<=len(x)<=4096 and np.isfinite(x).all();w=self.w;o=np.empty(len(x),np.float32);ptr=lambda a:None if a is None else a.ctypes.data
  a=[x,w['body.0.weight'],w['body.0.bias'],w['body.2.weight'],w['body.2.bias'],w.get('quantum.theta')]
  if self.dag:
   p=self.plan;r=self.fn(len(x),self.dim,*map(ptr,a),len(p.operations),ptr(self.ops),p.slots,p.terms,p.root_term,ptr(self.initial),ptr(self.coef),float(w['head.bias'][0]),ptr(o))
  else:
   r=self.fn(len(x),self.dim,*map(ptr,a+[self.mx,self.mz,self.coef]),len(self.keys),*map(ptr,[w.get('quantum.0.weight'),w.get('quantum.0.bias'),w['head.weight']]),float(w['head.bias'][0]),ptr(o))
  if r:raise RuntimeError('ranker call failed')
  return o

def tuple_tree(x):return tuple(tuple_tree(v) for v in x) if isinstance(x,list) else x

def run_rows(rows,ranker,t,c,f,budget=128):
 old={name:getattr(c,name) for name in ('closure','size','depth','atoms','facts')}
 for k,v in old.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
 out=[];stats=dict(calls=0,scores=0,reused_scores=0);start=time.perf_counter();features=[]
 try:
  def evaluate(x):features.extend(x);return ranker(x)
  for r in rows:
   rank,st=f.fast_rank(evaluate);proof,n=c.rollout((),r['formula'],budget,rank)
   if proof is not None:assert r['expected'] and t.check(r['formula'],proof),r['id']
   out.append((r['id'],n,hashlib.sha256(json.dumps(proof).encode()).hexdigest() if proof is not None else None))
   for k in stats:stats[k]+=st[k]
 finally:
  for k,v in old.items():setattr(c,k,v)
 return dict(proved=sum(x[2] is not None for x in out),nodes=sum(x[1] for x in out),seconds=time.perf_counter()-start,trace=out,stats=stats),features

def main():
 pa=argparse.ArgumentParser();pa.add_argument('--library',required=True);pa.add_argument('--out',required=True);a=pa.parse_args();t,c,n,f=pure_sources();p=B/'data/stem-fast-proof-fresh-panel.json.gz';assert sha(p)=='4484cc0c7c9b56076ac4ec025f40b4ed58a1bcddc10a6b842169afd5a85c9b9d';rows=json.loads(gzip.decompress(p.read_bytes()));rows=[{**r,'formula':tuple_tree(r['formula'])} for r in rows];assert len(rows)==180 and sum(x['expected'] for x in rows)==144
 out=dict(scope='Frozen proof-action ranker on stored 180-case panel without separate memory, 128-node bounded exact typed rollout, same feature score cache; not a new held-out family or Lean proof run',panel_sha256=sha(p),positive=144,invalid=36,rows=[])
 for seed in (261264,261265):
  base=B/'data/stem-cost-canonical-checkpoints';hp=base/f'stem-cost-hybrid-{seed}.npz';cp=base/f'stem-cost-classical-{seed}.npz';routes={'incumbent-hybrid':Ranker(hp,'hybrid',n),'R4-DAG-hybrid':Ranker(hp,'hybrid',n,a.library),'incumbent-classical':Ranker(cp,'classical',n)};res={k:[] for k in routes};diff=0.;features=[]
  for i in range(5):
   names=list(routes);random.Random(seed+i).shuffle(names)
   for k in names:
    r,fv=run_rows(rows,routes[k],t,c,f);res[k].append(r)
    if i==0 and k=='incumbent-hybrid':features=fv
  old=routes['incumbent-hybrid'];new=routes['R4-DAG-hybrid'];xx=np.array(features,np.float32);err=[]
  for i in range(0,len(xx),4096):err.extend(abs(old(xx[i:i+4096])-new(xx[i:i+4096])).tolist())
  assert all(r['trace']==res['incumbent-hybrid'][0]['trace'] for r in res['incumbent-hybrid']+res['R4-DAG-hybrid']),'changed proof/effort trace'
  med={k:statistics.median(v['seconds'] for v in rs) for k,rs in res.items()};row=dict(seed=seed,hybrid_sha256=sha(hp),classical_sha256=sha(cp),actual_feature_rows=len(xx),max_abs_score_error=max(err),scores_exact=sum(e==0 for e in err),DAG_multiplications=len(new.plan.operations),DAG_scratch=new.plan.slots,prior_direct_multiplications=sum((x|z).bit_count() for x,z in old.keys),median_s=med,results=res);out['rows'].append(row)
  print(seed,{k:(v[0]['proved'],v[0]['nodes'],round(med[k],5)) for k,v in res.items()},'score err',max(err),flush=True);Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
