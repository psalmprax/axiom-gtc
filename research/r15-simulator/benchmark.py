"""Independent exact dense graph Fourier and Clifford-Pauli echo references."""
import random,math,time,json,statistics
from pathlib import Path
from axiom_gtc.exact_quadratic_magic import QuadraticMagicSimulator
from axiom_gtc.exact_affine_path_batch import AffinePathBatchSimulator
from axiom_gtc.exact_separator_tensor import SeparatorLimit
from axiom_gtc.exact_frame_simulator import Cyclo,CZERO

ROOTS=((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(-1,0,0,0),(0,-1,0,0),(0,0,-1,0),(0,0,0,-1))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def neg(a):return tuple(-x for x in a)
def mul(a,b):
    p=[0]*7
    for i,x in enumerate(a):
        for j,y in enumerate(b):p[i+j]+=x*y
    for i in range(6,3,-1):p[i-4]-=p[i]
    return tuple(p[:4])
def dot(a,b):return (a&b).bit_count()%2


def dense_matrix(k,rng):
    # Invertibility is constructive: start identity and retain reversible row operations.
    a=[1<<i for i in range(k)];ops=[]
    for _ in range(12*k):
        i,j=rng.sample(range(k),2);a[i]^=a[j];ops.append((i,j))
    def solve_transpose(v):
        for i,j in ops:
            if v>>i&1:v^=1<<j
        return v
    for _ in range(8):
        v=rng.getrandbits(k);x=solve_transpose(v);y=0
        for i,r in enumerate(a):
            if x>>i&1:y^=r
        assert y==v
    return a,solve_transpose


def parity_gadget(mask,k,n):
    qs=[i for i in range(n) if mask>>i&1];target=qs[-1];fan=[('CX',i,target) for i in qs[:-1]];return fan+[('T' if k==1 else 'TDG',target)]+list(reversed(fan))


def magic_masks(n,m,rng):
    # Dense cross-partition T parities; make independent by unique pivots.
    piv=rng.sample(range(n),m);pivmask=sum(1<<i for i in piv);return [(rng.getrandbits(n)&~pivmask | (1<<piv[i]),rng.choice((1,7))) for i in range(m)]


def magic_expansion(magic):
    terms=[(0,(1,0,0,0))]
    for mask,k in magic:
        a=add((1,0,0,0),ROOTS[k]);b=add((1,0,0,0),neg(ROOTS[k]));terms=[(x,mul(q,a)) for x,q in terms]+[(x^mask,mul(q,b)) for x,q in terms]
    return terms


def graph_reference(word,k,magic,solve):
    mask=(1<<k)-1;total=(0,0,0,0)
    for shift,a in magic:
        w=word^shift;u=w&mask;v=w>>k;x=solve(v);total=add(total,neg(a) if dot(u,x) else a)
    return total


def cnot_word(w,gates):
    for _,a,b in gates:
        if w>>a&1:w^=1<<b
    return w


def graph_case(n,m,seed,compare_all=False):
    rng=random.Random(seed);h=n//2;mat,solve=dense_matrix(h,rng);magic=magic_masks(n,m,rng);core=[('H',i) for i in range(n)]+[('CZ',i,h+j) for i,row in enumerate(mat) for j in range(h) if row>>j&1]
    for mask,k in magic:core+=parity_gadget(mask,k,n)
    core += [('H',i) for i in range(n)]
    # Hide output chart with local reversible tails on each half; entanglement bound unchanged.
    tail=[]
    for _ in range(3*n):
        off=rng.choice((0,h));i,j=rng.sample(range(h),2);tail.append(('CX',off+i,off+j))
    g=core+tail;words=[rng.getrandbits(n) for _ in range(128)];words[0]=0;ids=[cnot_word(w,tail) for w in words];exp=magic_expansion(magic);expected=[Cyclo(graph_reference(w,h,exp,solve),h+m) for w in words]
    def run():
        q=QuadraticMagicSimulator(n,g);return q,q.basis_amplitudes(ids)
    cold,(q,v),times=timer(run);warm,v,warm_runs=timer(lambda:q.basis_amplitudes(ids));assert v==expected
    old=legacy(n,g,ids,v,compare_all,cold)
    norm=[complex(a)*2**h for a in v];r={'n':n,'magic_gadgets':m,'dense_bipartite_edges':sum(x.bit_count() for x in mat),'gates':len(g),'tail_CX':len(tail),'queries':len(ids),'exact_reference_matches':len(ids),'nonzero_amplitudes':sum(bool(a.coeffs!=(0,0,0,0)) for a in v),'normalized_max_amplitude':max(map(abs,norm)),'entanglement_min_entropy_lower_bound_bits':h-m,'state_scope':'final state across halves, local tail preserves; operator Schmidt norm bound','cold_s':cold,'warm_s':warm,'cold_runs':times,'warm_runs':warm_runs,'metrics':q.metrics(),'legacy':old};print('graph',r,flush=True);return r


def echo_reference(mat,magic):
    h=len(mat);mask=(1<<h)-1;state={0:(1,0,0,0)}
    for z,k in magic:
        l=z&mask;r=z>>h;left=sum(dot(row,r)<<i for i,row in enumerate(mat));right=0
        for i,row in enumerate(mat):
            if l>>i&1:right^=row
        x=left|(right<<h);sign=dot(l,left);a=add((1,0,0,0),ROOTS[k]);b=add((1,0,0,0),neg(ROOTS[k]));out={}
        for w,c in state.items():
            out[w]=add(out.get(w,(0,0,0,0)),mul(c,a));v=w^x;zv=mul(c,b)
            if sign^dot(z,w):zv=neg(zv)
            out[v]=add(out.get(v,(0,0,0,0)),zv)
        state={w:v for w,v in out.items() if any(v)}
    return {w:Cyclo(a,len(magic)) for w,a in state.items()}


def echo_case(n,m,seed):
    rng=random.Random(seed);h=n//2;mat,_=dense_matrix(h,rng);magic=magic_masks(n,m,rng);V=[('H',i) for i in range(n)]+[('CZ',i,h+j) for i,row in enumerate(mat) for j in range(h) if row>>j&1];g=V[:]
    for mask,k in magic:
        hh=[('H',i) for i in range(n) if mask>>i&1];g+=hh+parity_gadget(mask,k,n)+hh
    g+=list(reversed(V));expected=echo_reference(mat,magic);assert sum((a*a.conjugate() for a in expected.values()),CZERO)==Cyclo((1,0,0,0))
    words=sorted(expected,key=lambda i:abs(complex(expected[i])),reverse=True)[:120];zeros=[]
    while len(zeros)<8:
        w=rng.getrandbits(n)
        if w not in expected:zeros.append(w)
    ids=words+zeros
    def run():
        q=QuadraticMagicSimulator(n,g);return q,q.basis_amplitudes(ids)
    cold,(q,v),times=timer(run);warm,v,wr=timer(lambda:q.basis_amplitudes(ids));assert v==[expected.get(i,CZERO) for i in ids]
    old=legacy(n,g,ids,v,False,cold);r={'n':n,'magic_gadgets':m,'dense_bipartite_edges':sum(x.bit_count() for x in mat),'gates':len(g),'queries':len(ids),'exact_reference_matches':len(ids),'nonzero_reference_queries':len(words),'zero_reference_queries':len(zeros),'largest_reference_amplitude':max(abs(complex(expected[i])) for i in words),'smallest_nonzero_query_amplitude':min(abs(complex(expected[i])) for i in words),'intermediate_entanglement_entropy_bits':h,'state_scope':'intermediate V|0> maximally entangled across halves, final state not claimed maximally entangled','cold_s':cold,'warm_s':warm,'cold_runs':times,'warm_runs':wr,'metrics':q.metrics(),'legacy':old};print('echo',r,flush=True);return r


def timer(fn,k=3):
    ts=[]
    for _ in range(k):t=time.perf_counter();v=fn();ts.append(time.perf_counter()-t)
    return statistics.median(ts),v,ts

def legacy(n,g,ids,expected,compare_all,cold):
    try:
        t=time.perf_counter();q=AffinePathBatchSimulator(n,g);a=q.basis_amplitudes(ids if compare_all else ids[:1]);dt=time.perf_counter()-t;assert a==expected[:len(a)]
        if compare_all:
            tm,v,ts=timer(lambda:AffinePathBatchSimulator(n,g).basis_amplitudes(ids),2);assert v==expected;return {'route':'R14-affine-path','admitted':True,'exact_matches':len(v),'cold_s':tm,'cold_runs':ts,'r15_speedup':tm/cold,'metrics':q.metrics()}
        return {'route':'R14-affine-path','admitted':True,'one_query_exact_match':True,'cold_one_query_s':dt,'metrics':q.metrics()}
    except SeparatorLimit as exc:return {'route':'R14-affine-path','refused_default_caps':str(exc)}

if __name__=='__main__':
    rows=[]
    for n,m,seed,allq in [(12,4,15012,True),(16,4,15016,True),(24,6,15024,False),(64,8,15064,False),(128,8,15128,False),(256,8,15256,False)]:
        rows.append(graph_case(n,m,seed,allq));Path(__file__).with_name('graph-receipt.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    rows=[]
    for n,m,seed in [(16,5,15161),(64,8,15641),(128,8,15281)]:
        rows.append(echo_case(n,m,seed));Path(__file__).with_name('echo-receipt.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
