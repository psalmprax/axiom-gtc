"""Independent direct-state high precision check of the preregistered fresh panel."""
from random import Random
from pathlib import Path
import json
import mpmath as mp
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def direct_state(n,p,basis,dps):
    with mp.workdps(dps):
        state=[mp.mpc(0)]*(1<<n);state[basis]=mp.mpc(1)
        for op,*w in p:
            if op=='H':
                q,=w;target=[mp.mpc(0)]*len(state);h=1/mp.sqrt(2)
                for j,v in enumerate(state):
                    target[j^(1<<q)]+=h*v
                    target[j]+=(-1 if j>>q&1 else 1)*h*v
                    # H sends |1> to (|0>-|1>)/sqrt2, hence off-diagonal +.
                state=target
            elif op=='CX':
                c,t=w;target=[mp.mpc(0)]*len(state)
                for j,v in enumerate(state):target[j^((1<<t) if j>>c&1 else 0)]=v
                state=target
            elif op=='R':
                x,z,a=w
                q=lambda v:mp.mpf(v.numerator)/v.denominator
                angle=(q(a.r)+mp.pi*q(a.p))/2
                c,s=mp.cos(angle),mp.sin(angle);phase=mp.j**((x&z).bit_count()%4)
                target=[mp.mpc(0)]*len(state)
                for j,v in enumerate(state):
                    target[j]+=c*v
                    target[j^x]+=-mp.j*s*phase*(-1 if (z&j).bit_count()&1 else 1)*v
                state=target
            else:raise ValueError(op)
        return state


def expectation(n,p,obs,basis,dps):
    with mp.workdps(dps):
        state=direct_state(n,p,basis,dps);x,z=obs;phase=mp.j**((x&z).bit_count()%4)
        return sum(state[j^x].conjugate()*phase*(-1 if (z&j).bit_count()&1 else 1)*v for j,v in enumerate(state)).real


def fresh_panel():
    rng=Random(27010411)
    for n in (8,10,12):
        for j in range(3):
            p=[]
            for layer in range(4):
                for q in range(n):
                    p.append(('R',1<<q,1<<q,A.pi(rng.randrange(1,8),16)))
                    p.append(('R',0,1<<q,A.pi(rng.randrange(1,8),16)))
            for i in range(n//2+j*2):
                ws=rng.sample(range(n),rng.randrange(2,min(n,4)+1));x=z=0
                for q in ws:
                    label=rng.choice('XYZ')
                    if label in 'XY':x|=1<<q
                    if label in 'YZ':z|=1<<q
                p.append(('R',x,z,A.pi(rng.randrange(1,8),16)))
                a,b=rng.sample(range(n),2);p.append(('CX',a,b));p.append(('H',b))
            obs=(rng.randrange(1<<n),rng.randrange(1<<n))
            if obs==(0,0):obs=(1,1)
            basis=rng.randrange(1<<n)
            yield f'fresh-{n}-{j}',n,p,obs,basis


if __name__=='__main__':
    rows={r['key']:r for r in map(json.loads,Path('fresh.jsonl').read_text().splitlines())}
    with Path('high_precision_complete.jsonl').open('x') as out:
        for key,n,p,obs,basis in fresh_panel():
            r=rows[key];v=r['separator']
            ref=expectation(n,p,obs,basis,70)
            with mp.workdps(70):
                inside=mp.mpf(v['lower'])<=ref<=mp.mpf(v['upper'])
                assert not v['admitted'] or inside or abs(ref)<mp.mpf('1e-60') and v['lower']==v['upper']==0
                assert abs(mp.mpf(r['reference'])-ref)<mp.mpf('1e-12')
                out.write(json.dumps(dict(key=key,wires=n,reference=mp.nstr(ref,60),contained=inside))+'\n')
                out.flush()
                print(key,inside,mp.nstr(ref,20),flush=True)
