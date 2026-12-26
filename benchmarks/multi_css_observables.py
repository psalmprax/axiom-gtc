"""Matched multi-logical physical-index sampling/amplitude benchmark."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector
from axiom_gtc.multi_css_observables import MultiCSSBatch
from axiom_gtc.highrate_css64 import highrate_css64
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64

ROOT=Path(__file__).resolve().parents[1]
def scalar_sample(q,count,rng):
    p=abs(q.state)**2;p=p/p.sum()
    branches=rng.choice(len(p),size=count,p=p)
    coeff=rng.integers(0,1<<len(q.code.sx),size=count,dtype=np.uint64)
    words=[]
    for b,g in zip(branches,coeff):
        v=q.x
        for i,x in enumerate(q.code.lx):
            if int(b)>>i&1:v^=x
        for i,x in enumerate(q.code.sx):
            if int(g)>>i&1:v^=x
        words.append(v)
    return np.array(words,dtype=np.uint64)

def panel(code):
    rng=np.random.default_rng(261230);a=rng.normal(size=1<<code.k)+1j*rng.normal(size=1<<code.k);a/=np.linalg.norm(a)
    q=MultiCSSSector(code,a).pauli(1<<63,7)
    count=100_000;trials=[]
    for seed in range(261230,261233):
        t=time.perf_counter();words=scalar_sample(q,count,np.random.default_rng(seed));scalar_s=time.perf_counter()-t
        t=time.perf_counter();b=MultiCSSBatch(code);got=b.sample_z(q,count,np.random.default_rng(seed));packed_s=time.perf_counter()-t
        assert np.array_equal(words,got)
        indices=np.concatenate((words[:count//2],rng.integers(0,1<<64,count//2,dtype=np.uint64)))
        t=time.perf_counter();expected=np.array([q.amplitude(int(i)) for i in indices]);scalar_a=time.perf_counter()-t
        t=time.perf_counter();b=MultiCSSBatch(code);actual=b.amplitudes(q,indices);packed_a=time.perf_counter()-t
        error=float(np.max(abs(expected-actual)));assert error==0.
        trials.append({"seed":seed,"samples":count,"queries":count,"sample_seconds":[scalar_s,packed_s],"amplitude_seconds":[scalar_a,packed_a],"amplitude_error":error,"sample_sha256":hashlib.sha256(got.astype('<u8').tobytes()).hexdigest()})
    return {"n":code.n,"k":code.k,"rx":len(code.sx),"physical_support":q.support,"logical_state_bytes":q.state.nbytes,"lookup_bytes":b.table_bytes,
    "output_sample_bytes":count*8,"output_amplitude_bytes":count*16,"trials":trials,
    "sample_speedup":statistics.median(t['sample_seconds'][0] for t in trials)/statistics.median(t['sample_seconds'][1] for t in trials),
    "amplitude_speedup":statistics.median(t['amplitude_seconds'][0] for t in trials)/statistics.median(t['amplitude_seconds'][1] for t in trials)}

def run(new_code=None):
    files=["src/axiom_gtc/multi_css_sector.py","src/axiom_gtc/multi_css_observables.py","src/axiom_gtc/highrate_css64.py","src/axiom_gtc/parity_highrate_css64.py","benchmarks/multi_css_observables.py"]
    panels={"current":panel(highrate_css64()),"one_site":panel(parity_highrate_css64(1)),"two_site":panel(parity_highrate_css64(3))}
    for name,mask in (("one_site",1),("two_site",3)):
        panels[name]["exact_masks"]={k:[str(v) for v in getattr(parity_highrate_css64(mask),k)] for k in ("sx","sz","lx","lz")}
    if new_code is not None:
        panels["candidate"]=panel(new_code)
        panels["candidate"]["exact_masks"]={k:[str(v) for v in getattr(new_code,k)] for k in ("sx","sz","lx","lz")}
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},"panels":panels,
      "scope":"Actual framed multi-logical states. Identical seeded choices and explicit XOR coefficients, matched numerical physical amplitude queries, three trials each including lookup setup and output allocation. Not arbitrary 64-qubit simulation, hardware or physical gate performance."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--masks");a=p.parse_args()
    code=None
    if a.masks:
        raw=json.loads(Path(a.masks).read_text());code=MultiCSSCode(64,*(tuple(map(int,raw[k])) for k in ("sx","sz","lx","lz")))
    Path(a.out).write_text(json.dumps(run(code),indent=2)+"\n")
