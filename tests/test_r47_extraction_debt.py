from random import Random
import pytest
from axiom_gtc.r45_projective import F,Emitter,direct_error_values,simulate_lanes,extract_gates
from axiom_gtc.r46_projected_tensor import projected_product84
from axiom_gtc.r47_extraction_debt import paired_extraction

def cases(m,n,seed):
 rng=Random(seed);xs=[];ys=[]
 while len(xs)<n:
  error={F.anti[j]:rng.randrange(1,4096) for j in rng.sample(range(4095),m)};S=[0]*(2*m)
  for x,e in error.items():
   for i in range(2*m):S[i]^=F.mul(e,F.power(x,i+1))
  try:out,heads,c,*_=direct_error_values(S,False)
  except (ValueError,AssertionError):continue
  assert out==error;xs.append(sum(v<<(i*12) for i,v in enumerate(S)));ys.append(sum(v<<(i*24) for i,v in enumerate(heads))|(c<<(24*m)))
 return xs,ys

def test_paired_diagonal_marker():
 for m in (2,3,4):
  xs,ys=cases(m,16,4718+m);mark=(('PZ',(0,),(1,)),('CZ',(12,24),()),('PZ',(27,),(0,)))
  cb={0:0xaaaa,1:0xffff};want=sum((((y&1)^(((y>>12)&1)&((y>>24)&1))^(((y>>27)&1)&((cb[0]>>i)&1)))<<i) for i,y in enumerate(ys))
  b=Emitter();b.cbit=2;z,p,c=simulate_lanes(xs,24*m+49,paired_extraction(m,b,mark),seed=4721,initial_classical=cb);assert z==xs and p==want
  b=Emitter();b.cbit=2
  def ref():
   yield from extract_gates(m,b,fast=True,projector=projected_product84);yield from mark;yield from extract_gates(m,b,True,fast=True,projector=projected_product84)
  z,p,r=simulate_lanes(xs,24*m+49,ref(),seed=4721,initial_classical=cb);assert z==xs and p==want;assert c['CCX']<r['CCX']
  b=Emitter();b.cbit=2;z,p,k=simulate_lanes(xs,24*m+49,paired_extraction(m,b,mark,division_credit=True),seed=4722,initial_classical=cb);assert z==xs and p==want;assert k['CCX']<c['CCX']

def test_marker_refusal():
 for mark in [(('X',(0,),()),),(('HMR',(0,),(0,)),),(('PZ',(0,),(999,)),)]:
  with pytest.raises(ValueError):next(paired_extraction(2,Emitter(),mark))
