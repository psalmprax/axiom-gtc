"""Frozen blind mixed workload panels, separate from compiler route policy."""
import json,random,hashlib
from pathlib import Path
import frontier as gf,symmetry as gs,constants as cf,prime_photon as pf
def mixed_blocks(n,block,depth,complex_):
    result=[]
    for layer in gf.ring_layers(block,depth,complex_):
        result.append(tuple((a+i*block,b+i*block,g) for i in range(n) for a,b,g in layer))
    return tuple(result)
def perturb(layers):
    ll=list(layers);row=list(ll[0]);i,j,g=row[0];row[0]=(i,j,gf.C if g==gf.H else gf.H);ll[0]=tuple(row);return tuple(ll)
def random_q(m,k,rng):
    q=[0]*m
    for _ in range(k):q[rng.randrange(m)]+=1
    return q
def data(case):
    kind=case['kind'];seed=case['seed'];rng=random.Random(seed)
    if kind=='paired':
        m=case['m'];inp=(1,)*m;layers=(tuple((j,j+1,gf.H) for j in range(0,m,2)),)
        spec=dict(domain='gaussian',layers=layers,inputs=inp);groups=[tuple(range(j,j+2)) for j in range(0,m,2)]
    elif kind=='mixed-blocks':
        n=case['blocks'];b=case['block'];m=n*b;inp=(1,0)*(m//2);layers=mixed_blocks(n,b,case['depth'],True)
        spec=dict(domain='gaussian',layers=layers,inputs=inp);groups=[tuple(range(j,j+b)) for j in range(0,m,b)]
    elif kind=='ring':
        m=case['m'];inp=tuple(case['inputs']);layers=gf.ring_layers(m,case['depth'],True)
        spec=dict(domain='gaussian',layers=layers,inputs=inp);groups=[tuple(range(m))]
    elif kind in ('cube','cube-shuffle','cube-perturbed'):
        d=case['d'];m=1<<d;labels=list(range(m));rng.shuffle(labels);inp=[0]*m
        active=[j for j in range(m) if j&~6==0]
        if kind=='cube-shuffle':active=rng.sample(range(m),4)
        for j in active:inp[labels[j]]=1
        layers=gs.cube_layers(d,extra=(0,),shuffle=labels)
        if kind=='cube-perturbed':layers=perturb(layers)
        spec=dict(domain='gaussian',layers=layers,inputs=tuple(inp));groups=[tuple(range(m))]
    elif kind in ('cyclotomic','cyclotomic-perturbed'):
        d=case['d'];m=5*(1<<d);labels=list(range(m));rng.shuffle(labels);inp=[0]*m
        for j in range(5):inp[labels[j]]=1
        layers=cf.layers_for(d,case.get('mixer','golden'),kind=='cyclotomic-perturbed',labels)
        spec=dict(domain='cyclotomic',layers=layers,inputs=tuple(inp));groups=[tuple(range(m))]
    elif kind in ('fourier','fourier-shuffle'):
        m=case['m'];k=case['photons'];inp=pf.orbit_input(m,k) if kind=='fourier' else tuple(int(j in set(case['active'])) for j in range(m))
        spec=dict(domain='fourier',inputs=inp);groups=[tuple(range(m))]
    else:raise ValueError(kind)
    return spec,groups
def freeze(out):
    cases=[
      dict(name='A01',kind='paired',m=64,queries=192,seed=11801),
      dict(name='A02',kind='mixed-blocks',blocks=3,block=6,depth=3,queries=128,seed=11802),
      dict(name='B01',kind='ring',m=8,depth=4,inputs=[1,0]*4,queries=128,seed=11803),
      dict(name='B02',kind='ring',m=10,depth=3,inputs=[1]*10,queries=16,seed=11804),
      dict(name='C01',kind='cube',d=4,queries=256,seed=11805),
      dict(name='C02',kind='cube-shuffle',d=4,queries=256,seed=11806),
      dict(name='C03',kind='cube-perturbed',d=4,queries=128,seed=11807),
      dict(name='C04',kind='cube',d=6,queries=32,seed=11808),
      dict(name='D01',kind='cyclotomic',d=2,queries=256,seed=11809),
      dict(name='D02',kind='cyclotomic-perturbed',d=2,queries=256,seed=11810),
      dict(name='D03',kind='cyclotomic',d=2,mixer='rational',queries=192,seed=11811),
      dict(name='E01',kind='fourier',m=35,photons=7,queries=256,seed=11812),
      dict(name='E02',kind='fourier-shuffle',m=35,photons=7,active=[0,1,3,7,10,19,30],queries=256,seed=11813),
      dict(name='E03',kind='fourier-shuffle',m=37,photons=7,active=[0,1,3,7,10,19,30],queries=192,seed=11814),
      dict(name='E04',kind='fourier',m=16,photons=4,queries=192,seed=11815)]
    for case in cases:
        spec,groups=data(case);rng=random.Random(case['seed']+10000);m=len(spec['inputs']);inp=spec['inputs'];qs=[]
        for trial in range(case['queries']):
            if len(groups)>1:
                q=[0]*m
                for ws in groups:
                    k=sum(inp[w] for w in ws)
                    local=random_q(len(ws),k,rng)
                    if case['kind']=='paired':
                        # Observation panel includes many exact nonzero factor
                        # outcomes; every fourth query has an altered local pair.
                        local=[2,0] if rng.randrange(2) else [0,2]
                        if trial%4==0 and ws[0]==0:local=[1,1]
                    for w,x in zip(ws,local):q[w]=x
            else:q=random_q(m,sum(inp),rng)
            qs.append(q)
        case['inputs_frozen']=list(inp);case['outputs']=qs
        case['spec_hash']=hashlib.sha256(repr(spec).encode()).hexdigest()
    Path(out).write_text(json.dumps(cases,indent=2)+'\n')
if __name__=='__main__':freeze('fixtures.json')
