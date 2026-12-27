"""Independent exact/numeric replay of R13, including source CSS64 operators."""
import cmath,json,math,time,random,statistics,sys
from pathlib import Path
import numpy as np
from axiom_gtc.signed_walsh_trellis import SignedWalshHamiltonian
from axiom_gtc.nullspace_portfolio import compile_portfolio as r12
from axiom_gtc.walsh_portfolio import compile_walsh_portfolio as r13
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.parity_hamiltonian import CommutingCSSExponential


def chain_reference(fields,edges,delta,t,imag=False):
    # Independent sum over physical edge-selection histories; not a Walsh transform.
    def coef(a,b):
        return ((math.cosh(t*a),-math.sinh(t*a)) if imag else (math.cos(t*a),-1j*math.sin(t*a)))[b]
    dp=[1+0j,0j];n=len(fields)
    for i,f in enumerate(fields):
        new=[0j,0j]
        for p in (0,1):
            for q in (0,1) if i+1<n else (0,):
                k=((delta>>i)&1)^p^q;new[q]+=dp[p]*coef(f,k)*(coef(edges[i],q) if i+1<n else 1)
        dp=new
    return dp[0]


def chain_terms(fields,edges,xs=None):
    n=len(fields);xs=xs or [1<<i for i in range(n)];return [(w,x,0) for w,x in zip(fields,xs)]+[(w,x^y,0) for w,x,y in zip(edges,xs,xs[1:])]


def cnot_mask(w,c,t):return w^((1<<t) if w>>c&1 else 0)
def forward(w,cxs):
    for c,t in cxs:w=cnot_mask(w,c,t)
    return w

def clifford_twist(terms,czs,cxs,ss):
    out=[]
    for w,x,z0 in terms:
        z=z0
        for a,b in czs:z^=((1<<a) if x>>b&1 else 0)^((1<<b) if x>>a&1 else 0)
        # Use directly the conjugate phase from diagonal circuit D.|b>.
        phase_exp=((x&z0).bit_count()+2*sum(bool(x>>a&1 and x>>b&1) for a,b in czs)-(x&z).bit_count())%4
        if phase_exp%2:raise AssertionError('CZ phase')
        w*=(-1 if phase_exp==2 else 1)
        before=(x&z).bit_count();z^=x&ss;phase_exp=(before+(x&ss).bit_count()-(x&z).bit_count())%4
        if phase_exp%2:raise AssertionError('S phase')
        w*=(-1 if phase_exp==2 else 1)
        before=(x&z).bit_count()
        for c,t in cxs:x=cnot_mask(x,c,t);z=cnot_mask(z,t,c)
        phase_exp=(before-(x&z).bit_count())%4
        if phase_exp%2:raise AssertionError('CX phase')
        w*=(-1 if phase_exp==2 else 1);out.append((w,x,z))
    return out

def diagonal_phase(w,czs,ss):return (1j)**((2*sum(bool(w>>a&1 and w>>b&1) for a,b in czs)+(w&ss).bit_count())%4)

def median(fn,repeats=3):
    times=[]
    for j in range(repeats):
        t=time.perf_counter();v=fn();times.append(time.perf_counter()-t)
    return statistics.median(times),v,times

def metrics(v,e):
    vals=np.array(v);expected=np.array(e);big=np.abs(expected)>1e-8
    return {'max_abs_error':float(np.max(np.abs(vals-expected))),'max_relative_among_gt_1e-8':float(np.max(np.abs(vals[big]-expected[big])/np.abs(expected[big]))) if big.any() else None,'large_expected_amplitude_queries':int(big.sum()),'largest_expected_amplitude':float(np.max(np.abs(expected)))}

def chain_cases():
    rng=random.Random(13717);rows=[]
    for n in (10,16,32,64,128,256):
        f=[rng.choice([-3,-2,-1,1,2,3]) for _ in range(n)];e=[rng.choice([-3,-2,-1,1,2,3]) for _ in range(n-1)];terms=chain_terms(f,e);czs=[tuple(rng.sample(range(n),2)) for _ in range(2*n)];cxs=[tuple(rng.sample(range(n),2)) for _ in range(3*n)];ss=rng.getrandbits(n);b0=rng.getrandbits(n);words=clifford_twist(terms,czs,cxs,ss);initial=forward(b0,cxs)
        t=math.pi/2-.012;target=0
        for w,x,z in terms:
            if w%2:target^=x
        deltas=[target]+[target^(1<<i) for i in range(n)]+[target^(1<<rng.randrange(n))^(1<<rng.randrange(n)) for _ in range(255)];deltas=deltas[:256];ids=[forward(b0^d,cxs) for d in deltas]
        def ref():return [chain_reference(f,e,d,t)*diagonal_phase(d^b0,czs,ss)*diagonal_phase(b0,czs,ss).conjugate() for d in deltas]
        ref_t,expected,_=median(ref);h=SignedWalshHamiltonian(n,words,initial);cold,vals,cold_runs=median(lambda:SignedWalshHamiltonian(n,words,initial).amplitudes(ids,t));warm,v,warm_runs=median(lambda:h.amplitudes(ids,t));m=metrics(vals,expected);assert m['max_abs_error']<2e-12 and m['max_relative_among_gt_1e-8']<1e-9
        try:
            old,decision=r12(n,words,initial)
            if n<=10:
                old_t,oldvals,old_runs=median(lambda:[q.amplitude(i,t) for q in [r12(n,words,initial)[0]] for i in ids],2);assert max(abs(a-b) for a,b in zip(oldvals,vals))<2e-12;r12_status={'route':decision,'seconds':old_t,'timings':old_runs,'cold_speedup':old_t/cold}
            else:r12_status={'route':decision,'admitted':True}
        except ValueError as ex:r12_status={'refused':str(ex)}
        c=h.certificate();row={'n':n,'terms':len(words),'rank':c['global_x_rank'],'nullity':c['nullity'],'width':c['max_live_variables'],'work_per_query':c['contraction_work_per_query'],'coherent_histories':c['coherent_paths_per_reachable_target'],'chart':c['chart'],'elimination':c['elimination'],'queries':len(ids),'ref_s':ref_t,'cold_s':cold,'cold_timings':cold_runs,'warm_s':warm,'warm_timings':warm_runs,'r12':r12_status,**m};rows.append(row);print('chain',n,row,flush=True)
    return rows

def css_case():
    css=rank_exchange_css64();xs=css.sx;assert len(xs)==20
    f=[-1]*len(xs);e=[2 if i%2 else -2 for i in range(len(xs)-1)];terms=chain_terms(f,e,xs)+[(-1,0,z) for z in css.sz];t=math.pi/2-.025;rng=random.Random(13345);target=(1<<len(xs))-1;ds=[target]+[target^(1<<i) for i in range(len(xs))]+[target^(1<<rng.randrange(len(xs)))^(1<<rng.randrange(len(xs))) for _ in range(128)];words=[]
    for d in ds:
        x=0
        for i,b in enumerate(xs):
            if d>>i&1:x^=b
        words.append(x)
    # Explicitly outside CSS X support.
    while True:
        x=rng.getrandbits(64)
        if any((x&z).bit_count()%2 for z in css.sz):break
    words+=[x]
    expected=[cmath.exp(1j*t*len(css.sz))*chain_reference(f,e,d,t) for d in ds]+[0];h=SignedWalshHamiltonian(64,terms);cold,vals,ts=median(lambda:SignedWalshHamiltonian(64,terms).amplitudes(words,t));m=metrics(vals,expected);assert m['max_abs_error']<1e-12
    try:r12(64,terms);old='admitted'
    except ValueError as exc:old=str(exc)
    hh,decision=r13(64,terms);assert decision['route']=='R13-signed-Walsh';kchecks=[]
    # Exact H and H^2 independently enumerate physical Pauli shifts (including diagonal energy).
    src={0:1}
    for k in range(1,4):
        nxt={}
        for i,a in src.items():
            for w,x,z in terms:nxt[i^x]=nxt.get(i^x,0)+w*a*(-1)**((i&z).bit_count()%2)
        src={i:a for i,a in nxt.items() if a}
        for word in list(src)[:6]+words[-2:]:
            assert h.power_amplitude(word,k)==(src.get(word,0),0);kchecks.append((k,word))
    # use same R12 two-product actual workload as a preservation control.
    oldbase=[(-1,x,0) for x in xs]+[(-1,0,z) for z in css.sz];dep=[]
    for block in (xs[:10],xs[10:]):
        q=0
        for a in block:q^=a
        dep.append(q)
    base=oldbase+[(2,dep[0],0),(3,dep[1],0)];a,route=r13(64,base);b,routed=r12(64,base);assert route['route']==routed['route'];assert all(abs(a.amplitude(i,.23)-b.amplitude(i,.23))<1e-12 for i in words[:16])
    row={'scope':'actual frozen 64/12 CSS stabilizers, synthetic adjacent redundant-product Hamiltonian; not improved code','terms':len(terms),'queries':len(words),'rank':len(xs),'nullity':len(e),'width':h.width,'work':h.work,'r12':old,'r13_route':decision,'r12_small_case_retained':route['route'],'cold_s':cold,'cold_timings':ts,'exact_H_power_probes':len(kchecks),**m};print('CSS64',row,flush=True);return row


def grid_reference(weights,n,t,delta):
    # Independent row transfer on dual spin configurations, O(rows*2^(2*width)).
    # No elimination-order reuse. For 8x8, each row is represented by 256 states.
    spins=np.array([[(-1)**(v>>j&1) for j in range(n)] for v in range(1<<n)],dtype=float)
    site,horiz,vert=weights;d=np.ones(1<<n,complex)/(1<<n)
    for row in range(n):
        local=(spins@site[row])+((spins[:,:-1]*spins[:,1:])@horiz[row]);sign=np.prod(np.where([(delta>>(row*n+j))&1 for j in range(n)],spins,1),axis=1);f=np.exp(-1j*t*local)*sign
        if row:d=(d@np.exp(-1j*t*((spins*vert[row-1])@spins.T)))/(1<<n)
        d*=f
    return sum(d)

def grid_case():
    n=8;rng=np.random.default_rng(13231);s=rng.integers(1,4,size=(n,n));h=rng.integers(1,4,size=(n,n-1));v=rng.integers(1,4,size=(n-1,n));terms=[]
    for i in range(n):
        for j in range(n):
            x=1<<(i*n+j);terms.append((int(s[i,j]),x,0))
    for i in range(n):
        for j in range(n-1):terms.append((int(h[i,j]),3<<(i*n+j),0))
    for i in range(n-1):
        for j in range(n):terms.append((int(v[i,j]),(1<<(i*n+j))|(1<<((i+1)*n+j)),0))
    q=0
    for w,x,_ in terms:
        if w%2:q^=x
    ids=[q]+[q^(1<<i) for i in range(20)];t=math.pi/2-.008;engine=SignedWalshHamiltonian(64,terms,max_width=12);cold,vals,ts=median(lambda:SignedWalshHamiltonian(64,terms,max_width=12).amplitudes(ids,t));ref=[grid_reference((s,h,v),n,t,d) for d in ids];m=metrics(vals,ref);assert m['max_abs_error']<2e-12
    try:r12(64,terms);old='admitted'
    except ValueError as exc:old=str(exc)
    row={'terms':len(terms),'rank':64,'nullity':len(terms)-64,'width':engine.width,'work':engine.work,'elimination':engine.strategy,'queries':len(ids),'cold_s':cold,'cold_timings':ts,'r12':old,**m};print('grid',row,flush=True);return row

if __name__=='__main__':
    out={'chain':chain_cases(),'css64':css_case(),'grid':grid_case()};Path(__file__).with_name('receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False))
