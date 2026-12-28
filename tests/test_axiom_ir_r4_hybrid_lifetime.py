import itertools
from dataclasses import replace
from pathlib import Path
import shutil,subprocess
import numpy as np
import pytest
from axiom_gtc.frozen_pauli_readout import FrozenReadout,compile_readout
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.lifetime_pauli_readout import (make_plan,optimal_order,verify_plan,make_dag_plan,verify_dag_plan,unrolled_source,LifetimeFrozenReadout,DAGFrozenReadout,UnrolledDAGFrozenReadout)
ROOT=Path(__file__).resolve().parents[1]

def brute_cost(keys,order):
 prefixes=set()
 for x,z in keys:
  path=tuple(2*q+bool(z>>q&1) for q in order if (x|z)>>q&1)
  prefixes.update(path[:j] for j in range(1,len(path)+1))
 return len(prefixes)

def test_exact_order_dp_replays_all_small_permutations():
 rng=np.random.default_rng(20261228)
 for _ in range(25):
  keys=set()
  for v in rng.integers(0,3,size=(20,4)):
   x=sum(1<<q for q,w in enumerate(v) if w==1);z=sum(1<<q for q,w in enumerate(v) if w==2);keys.add((x,z))
  keys=tuple(sorted(keys));cost,order=optimal_order(keys)
  assert cost==min(brute_cost(keys,p) for p in itertools.permutations(range(4)))
  assert cost==brute_cost(keys,order)

def test_actual_plan_and_negative_controls():
 theta=np.random.default_rng(11).normal(size=16);keys,_,_=compile_readout(theta);keys=tuple(keys);p=make_plan(keys);d=make_dag_plan(keys)
 assert len(p.operations)==99 and p.slots==3 and len(d.operations)==59 and d.slots==6
 assert verify_plan(keys,p) and verify_dag_plan(keys,d)
 a=list(p.operations);src,dst,j,t=a[-1];a[-1]=(src,dst,j^1,t)
 with pytest.raises(ValueError):verify_plan(keys,replace(p,operations=tuple(a)))
 a=list(d.operations);s1,s2,dst,t=a[-1];a[-1]=(s1,s1,dst,t)
 with pytest.raises(ValueError):verify_dag_plan(keys,replace(d,operations=tuple(a)))
 assert unrolled_source(keys,d)==(ROOT/'native/lifetime_trie/frozen_r4_dag.c').read_text()

@pytest.fixture(scope='module')
def libraries(tmp_path_factory):
 cc=shutil.which('cc')
 if not cc:pytest.skip('native C compiler unavailable')
 d=tmp_path_factory.mktemp('lifetime');paths=[]
 for name in ('lifetime_trie','frozen_r4_dag'):
  p=d/(name+'.so');subprocess.run([cc,'-O3','-fPIC','-shared',str(ROOT/f'native/lifetime_trie/{name}.c'),'-o',str(p),'-lm'],check=True);paths.append(p)
 return paths

def test_special_angles_random_and_all_routes(libraries):
 rng=np.random.default_rng(7343);x=np.vstack([np.zeros((1,8)),np.ones((1,8)),np.full((1,8),-1.),rng.uniform(-1,1,(50,8))])
 for t in (np.zeros(16),np.full(16,np.pi/2),rng.normal(size=16)):
  projection=rng.normal(size=(5,23));truth=QuantumFeatures().features(x,t)@projection.T
  arms=[FrozenReadout(t,projection),LifetimeFrozenReadout(t,projection),LifetimeFrozenReadout(t,projection,libraries[0]),DAGFrozenReadout(t,projection),DAGFrozenReadout(t,projection,libraries[0]),UnrolledDAGFrozenReadout(t,projection,libraries[1])]
  for arm in arms:np.testing.assert_allclose(arm(x),truth,atol=1e-10,rtol=0)

def test_domain_rejects_bad_inputs(libraries):
 t=np.zeros(16);a=UnrolledDAGFrozenReadout(t,np.eye(23),libraries[1]);
 for bad in (np.empty((0,8)),np.zeros((4,7)),np.full((4,8),np.nan)):
  with pytest.raises(ValueError):a(bad)
