"""Independent older polynomial checker vs new bit-plane moment checker.
Same exact signatures, repeated paired timings, explicit tamper controls.
"""
import argparse,json,random,time,statistics,tracemalloc,signal
from pathlib import Path
from axiom_gtc.intrinsic_phase_rank import fast_phase_certificate
from axiom_gtc.modular_phase_geometry import phase_congruence
from axiom_gtc.affine_phase_network import phase_signature
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def measure(fn,p,repeat):
    times=[]
    for _ in range(repeat):
        t=time.perf_counter();value=fn(p);times.append(time.perf_counter()-t)
    return statistics.median(times),value

def run(n,terms,seed):
    rr=random.Random(seed);d={rr.getrandbits(n) or 1:rr.randrange(1,8) for _ in range(terms)};p=tuple(('R',0,m,A.pi(k,4)) for m,k in d.items());q=p+tuple(('R',0,m,A.pi(1,4)) for m in range(1,16));bad=q+(('R',0,1,A.pi(1,4)),)
    a,b,c=(phase_signature(n,x) for x in (p,q,bad));assert fast_phase_certificate(a)==fast_phase_certificate(b) and fast_phase_certificate(a)!=fast_phase_certificate(c)
    fast,fa=measure(fast_phase_certificate,a,3);row={'wires':n,'terms':len(d),'fast_seconds':fast,'fast_equivalent_and_tamper':True}
    try:
        signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('old checker 20s budget')));signal.alarm(20)
        old,oa=measure(phase_congruence,a,2);assert oa==phase_congruence(b) and oa!=phase_congruence(c);row.update(old_seconds=old,measured_speedup=old/fast,old_equivalent_and_tamper=True)
    except TimeoutError as e:row['old_refused']=str(e)
    finally:signal.alarm(0)
    if n<=64:
        for k,fn in [('fast',fast_phase_certificate),('old',phase_congruence)]:
            tracemalloc.start();v=fn(a);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();row[k+'_peak_bytes']=peak
    return row
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();rows=[]
    for n,terms in ((16,48),(32,64),(64,64),(128,32),(256,12)):
        t=time.perf_counter();r=run(n,terms,91831+n);rows.append(r);a.out.write_text(json.dumps({'scope':'exact equivalent checker, same modulo-8 laws','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(r,round(time.perf_counter()-t,2),flush=True)
