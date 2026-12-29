"""Full GF4096 signed branch replay with random and forced interior zero charts."""
from collections import Counter
import argparse,json,time,random,sys
from pathlib import Path
from axiom_gtc import r45_projective as R
from axiom_gtc.r46_zerochart import extract_zero_gates,width,pack_heads,unpack_heads,packing_bound,chart_error_values

def synd(e,m=35):
    a=[0]*(2*m)
    for x,v in e.items():
        for i in range(2*m):a[i]^=R.F.mul(v,R.F.power(x,i+1))
    return a

def force_chart(rng,k,m=35):
    """Independent nullspace of k extension-node chart values on 2k+1 distinct roots.
    Solve 2k equations over GF4096, require full row rank and nonzero amplitudes.
    """
    _,C=R.node_chart(m);n=2*k+1;F=R.F
    for attempt in range(128):
        xs=rng.sample(range(1,4096),n);cols=[]
        for x in xs:
            s=synd({x:1},m);y=[0]*k
            for b,c in zip(s,C):
                for i in range(k):y[i]^=R.kmul(b,c[i])
            cols.append([v for z in y for v in (z&4095,z>>12)])
        A=[list(a) for a in zip(*cols)];rank=0;piv=[]
        for j in range(n):
            l=next((i for i in range(rank,2*k) if A[i][j]),None)
            if l is None:continue
            A[rank],A[l]=A[l],A[rank];inv=F.inv(A[rank][j]);A[rank]=[F.mul(v,inv) for v in A[rank]]
            for i in range(2*k):
                if i!=rank:
                    z=A[i][j];A[i]=[a^F.mul(z,b) for a,b in zip(A[i],A[rank])]
            piv.append(j);rank+=1
            if rank==2*k:break
        if rank!=2*k:continue
        free=next(j for j in range(n) if j not in piv);e=[0]*n;e[free]=1
        for i,j in enumerate(piv):e[j]=A[i][free]
        if all(e):
            assert all(not v for v in R.chart(synd(dict(zip(xs,e)),m))[:k])
            return dict(zip(xs,e))
    raise RuntimeError('failed forced chart fixture')

def panel(seed=464671):
    rng=random.Random(seed);rows=[]
    for w in range(36):
        for rep in range(2):
            rows.append((dict(zip(rng.sample(range(1,4096),w),[rng.randrange(1,4096) for _ in range(w)])),0))
    for k in (1,2,3,4,5,8,12,16,17):
        for rep in range(2):
            rows.append((force_chart(rng,k),k))
    return rows

def run(rows,m=35,seed=464672,fast=True,measured=True):
    xs=[];ys=[];meta=[];b=R.Emitter();start=time.monotonic()
    for e,k in rows:
        s=synd(e,m);chart=R.chart(s);heads,c,flags=R.extract(chart,True)
        try:
            old,*_=R.direct_error_values(s,True);old_outcome='exact' if old==e else 'wrong'
        except (ValueError,AssertionError):old_outcome='refused'
        out,N,D,rank=chart_error_values(chart)
        assert out==e
        x=sum(v<<(12*i) for i,v in enumerate(s));mask=sum(int(v)<<i for i,v in enumerate(flags))
        y=sum(v<<(24*i) for i,v in enumerate(heads))|(c<<(24*m))|(mask<<(24*m+48+int(fast)))
        val=pack_heads(heads,flags);a,f=unpack_heads(val,m)
        assert (a,f)==(heads,flags)
        assert val.bit_length()<=packing_bound(m).bit_length()
        xs.append(x);ys.append(y);meta.append(dict(weight=len(e),forced_initial_zero_nodes=k,locations=list(e),magnitudes=list(e.values()),flips=[i for i,v in enumerate(flags) if v],historical_word_synthesis=old_outcome,pade_degree=len(D)-1,pade_rank=rank))
    y,p,forward=R.simulate_lanes(xs,width(m,fast),extract_zero_gates(m,b,fast=fast,measured=measured),seed=seed)
    assert y==ys and p==0
    z,p,reverse=R.simulate_lanes(y,width(m,fast),extract_zero_gates(m,b,True,fast=fast,measured=measured),seed=seed+1)
    assert z==xs and p==0
    c=Counter(forward);c.update(reverse)
    return dict(width=width(m,fast),fast=fast,measured_selector=measured,lanes=len(rows),forward=forward,reverse=reverse,total=dict(c),phase_errors=0,restoration_errors=0,elapsed_s=time.monotonic()-start,packed_head_bits=packing_bound(m).bit_length(),rows=meta)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('output',type=Path);a.add_argument('--unitary-selector',action='store_true');args=a.parse_args()
    data=run(panel(),measured=not args.unitary_selector)
    args.output.write_text(json.dumps(data,indent=2)+'\n');print({k:v for k,v in data.items() if k!='rows'})
