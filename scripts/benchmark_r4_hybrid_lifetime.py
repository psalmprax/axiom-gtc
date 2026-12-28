"""Fresh evaluation of R4-inspired exact lifetime reuse on actual frozen models.

All models and the prior train/validation/test split are preserved. Validation
chooses routes without labels; held-out metrics/profiles are not used to select.
"""
import argparse,gzip,hashlib,json,math,statistics,time,random
from pathlib import Path
import numpy as np
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.lifetime_pauli_readout import LifetimeFrozenReadout,DAGFrozenReadout,UnrolledDAGFrozenReadout
from axiom_gtc.frozen_pauli_readout import FrozenReadout
ROOT=Path(__file__).resolve().parents[1]
FOLDERS=('qtransformer-checkpoints','qtransformer-native','qtransformer-sparse','qtransformer-sparse-second')
TEXT_SHA='d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0'
GZIP_SHA='ab11b95e6c0150df76bad018f6f6593c6f361a2b0a72f04778403d2c7d736eed'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def data():
 p=ROOT/'benchmarks/data/qtoken_alice_normalized.txt.gz';raw=gzip.decompress(p.read_bytes());assert hashlib.sha256(raw).hexdigest()==TEXT_SHA and sha(p)==GZIP_SHA
 alpha=' abcdefghijklmnopqrstuvwxyz';ids=np.array([alpha.index(c) for c in raw.decode()]);bounds=(0,len(ids)*7//10,len(ids)*85//100,len(ids));return tuple(ids[a:b] for a,b in zip(bounds,bounds[1:])),bounds

def blocks(ids):
 n=len(ids)-1;count=(n+23)//24;x=np.zeros((count,24),int);y=x.copy();m=np.zeros(x.shape,bool);x.ravel()[:n]=ids[:-1];y.ravel()[:n]=ids[1:];m.ravel()[:n]=True;return x,y,m

def forward(model,x):
 s=time.perf_counter();logits=np.concatenate([model(x[i:i+16]) for i in range(0,len(x),16)]);return logits,time.perf_counter()-s

def metrics(l,y,m):
 p=l-l.max(-1,keepdims=True);loss=np.log(np.exp(p).sum(-1))-np.take_along_axis(p,y[:,:,None],axis=-1).squeeze(-1)
 return dict(nll=float(loss[m].mean()),perplexity=float(np.exp(loss[m].mean())),accuracy=float((l.argmax(-1)[m]==y[m]).mean()),targets=int(m.sum()))

def candidate(path,lib=None,dag=False,unrolled=False):
 model=FrozenCausalModel(path,'compiled');model.compiled=(UnrolledDAGFrozenReadout if unrolled else DAGFrozenReadout if dag else LifetimeFrozenReadout)(model.theta,model.proj,lib);return model

def summarize(times):return {k:dict(median_s=statistics.median(v),all_s=v) for k,v in times.items()}
def measure(routes,x,refkey,repeats,*,labels=None,seed=1):
 rng=random.Random(seed);times={k:[] for k in routes};err={k:0. for k in routes};argdiff={k:0 for k in routes};results={};reference=None
 for i in range(repeats):
  names=list(routes);rng.shuffle(names);run={}
  for k in names:
   run[k],t=forward(routes[k],x);times[k].append(t)
  base=run[refkey]
  if reference is None:reference=base
  else:assert np.array_equal(reference,base)
  for k,v in run.items():
   if 'classical' not in k:err[k]=max(err[k],float(np.max(abs(v-base))));argdiff[k]=max(argdiff[k],int(np.count_nonzero(v.argmax(-1)!=base.argmax(-1))))
   if labels is not None:results[k]=metrics(v,*labels)
 return dict(timing=summarize(times),max_logit_error=err,all_position_argmax_disagreements=argdiff,metrics=results)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--library',required=True);ap.add_argument('--unrolled-library',required=True);ap.add_argument('--out',required=True);ap.add_argument('--repeats',type=int,default=5);a=ap.parse_args();parts,bounds=data();vx,_,_=blocks(parts[1]);tx,ty,tm=blocks(parts[2]);rows=[]
 for i,folder in enumerate(FOLDERS):
  f=ROOT/'benchmarks/data'/folder;h=next(f.glob('hybrid-matched-*.npz'));c=next(f.glob('classical-matched-*.npz'));ce=next(f.glob('classical-wall-*.npz'))
  routes={'native-circuit':FrozenCausalModel(h,'native'),'R11-portable':FrozenCausalModel(h,'compiled'),'R11-native':FrozenCausalModel(h,'compiled-native'),'R4-portable':candidate(h),'R4-native':candidate(h,a.library),'R4-DAG-portable':candidate(h,dag=True),'R4-DAG-native':candidate(h,a.library,dag=True),'R4-DAG-unrolled':candidate(h,a.unrolled_library,unrolled=True)}
  for model in routes.values():model(vx[:16]) # warm all routes equally before measurements
  p=routes['R4-native'].compiled.plan;dag=routes['R4-DAG-native'].compiled.plan;old=routes['R11-portable'].compiled
  resource=dict(prior_nodes=len(old.nodes),new_nodes=len(p.operations),prior_portable_trie_rows=1+len(old.nodes),new_live_slots=p.slots,dag_multiplications=len(dag.operations),dag_live_slots=dag.slots,dag_peak_trie_and_monomial_values_per_row=dag.slots+dag.terms,terms=p.terms,optimal_coordinate_order=p.order,old_peak_trie_and_monomial_values_per_row=1+len(old.nodes)+len(old.ends),new_peak_trie_and_monomial_values_per_row=p.slots+p.terms,new_native_declared_slot_capacity=16,prior_native_declared_slot_capacity=1025,scope='explicit numerical trie and output monomial values; excludes trig array, BLAS and model activations; not process RSS')
  calibration=measure(routes,vx,'native-circuit',3,seed=20261228+i);med={k:v['median_s'] for k,v in calibration['timing'].items()};valid=lambda k:calibration['max_logit_error'][k]<1e-10 and calibration['all_position_argmax_disagreements'][k]==0
  old_best=min((k for k in routes if not k.startswith('R4') and valid(k)),key=med.get);new_best=min((k for k in routes if k.startswith('R4') and valid(k)),key=med.get);admitted=med[old_best]>=1.05*med[new_best];selected=new_best if admitted else old_best
  routes.update({'classical-matched':FrozenCausalModel(c,'classical'),'classical-extended':FrozenCausalModel(ce,'classical')});routes['classical-matched'](vx[:16]);routes['classical-extended'](vx[:16])
  test=measure(routes,tx,'native-circuit',a.repeats,labels=(ty,tm),seed=20261300+i)
  assert all(test['max_logit_error'][k]<1e-10 and test['all_position_argmax_disagreements'][k]==0 for k in routes if 'classical' not in k)
  row=dict(folder=folder,checkpoint_sha256=sha(h),classical_matched_sha256=sha(c),classical_extended_sha256=sha(ce),resource=resource,validation=calibration,prior_selected=old_best,candidate_selected=new_best,admitted_on_validation=admitted,selected=selected,test=test);rows.append(row)
  print(folder,'DP',resource['prior_nodes'],resource['new_nodes'],'slots',p.slots,'DAG',len(dag.operations),dag.slots,'validation',old_best,new_best,admitted,'test',[(k,round(v['median_s'],4),round(test['metrics'][k]['perplexity'],5)) for k,v in test['timing'].items()],flush=True)
  out=dict(scope='Frozen actual character language-model checkpoints, exact ideal circuit readout; no physical QEC or training changes',corpus_sha256=TEXT_SHA,boundaries=bounds,context=24,validation_uses_labels=False,admission='at least 1.05x calibration median improvement over fastest earlier equivalent route, zero argmax differences and max error <1e-10',threads='single-thread OpenBLAS/OMP requested',native_library_sha256=sha(a.library),unrolled_library_sha256=sha(a.unrolled_library),rows=rows)
  Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
