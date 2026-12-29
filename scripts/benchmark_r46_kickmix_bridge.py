"""Actual official KMB export and signed-basis replay of R45/R46 modules.

No claim of a complete DQI decoder: extraction, isolated projected
multiplication, and normalized-root phase each have explicit contracts.
"""
import argparse,json,hashlib,time,tempfile
from pathlib import Path
from random import Random
import numpy as np
import kickmix as km
from axiom_gtc import r45_projective as R
from axiom_gtc.r46_projected_tensor import projected_product84
from axiom_gtc.r46_kickmix_bridge import write_kmx,export_kmb
from axiom_gtc.r45_measured_root import root_mark
from axiom_gtc.r42_syndrome_character import dual_tables
from scripts.benchmark_r45_projective import synd

def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def bits(inputs,width):
    return np.array([[(v>>i)&1 for v in inputs] for i in range(width)],dtype=bool)
def packing(a):
    return [sum(int(v)<<i for i,v in enumerate(a[:,j])) for j in range(a.shape[1])]
def replay(kmb,receipt,inputs,want,phases,cb,seed):
    c=km.Circuit.from_file(str(kmb),format="kmb")
    n=receipt["quantum_width_declared"];off=receipt["classical_offset"]
    if c.num_qubits!=n:raise ArithmeticError("width mismatch")
    initial=bits(inputs,n); q=km.array([km.q(i) for i in range(n)])
    sim=km.Simulator(batch_size=len(inputs),seed=seed,debug_print=False,counting_operations=True)
    sim.use_same_registers_as(c);sim.write_across_shots(q,initial)
    if cb:
        coords=km.array([km.b(i+off) for i in sorted(cb)])
        cbits=np.array([[(cb[i]>>j)&1 for j in range(len(inputs))] for i in sorted(cb)],dtype=bool)
        sim.write_across_shots(coords,cbits)
    start=time.monotonic();sim.do(c);elapsed=time.monotonic()-start
    actual=packing(sim.read_across_shots(q));phase=sum(int(v)<<i for i,v in enumerate(sim.read_phase_flipped_across_shots()))
    value_err=sum(a!=b for a,b in zip(actual,want));phase_err=(phase^phases).bit_count()
    if cb and not np.array_equal(sim.read_across_shots(coords),cbits):raise ArithmeticError("runtime mask changed")
    if off:
        scratch=km.array([km.b(i) for i in range(off)])
        # Allocated address range comprises all scratch, including unused.
        if sim.read_across_shots(scratch).any():raise ArithmeticError("classical scratch leak")
    stats=sim.operation_statistics()
    return dict(shots=len(inputs),seed=seed,value_errors=value_err,phase_errors=phase_err,
        observed_phase_mask=hex(phase),expected_phase_mask=hex(phases),runtime_masks_preserved=True,
        helper_bits_restored=True,active_toffoli_like=int(stats.num_toffoli_like),
        active_native_counts=dict(stats),seconds=elapsed,output_sha256=hashlib.sha256(json.dumps(actual,separators=(",",":")).encode()).hexdigest())

def run(out,name,gates,width,policy,inputs,want,phases=0,cb=None,seed=464811,cache_slots=64):
    p=out/(name+".kmx");k=out/(name+".kmb");t=time.monotonic()
    info=write_kmx(p,gates,width,policy,cache_slots)
    # Parsing roundtrip is through the original library; the exact bytes
    # are subsequently loaded again for replay instead of reusing object.
    c,actual=export_kmb(p,k)
    if info["native_instructions"]!=actual["native_instructions"]:raise ArithmeticError("native instruction count mismatch")
    r=dict(name=name,**info,**{f"official_{a}":b for a,b in actual.items()},export_seconds=time.monotonic()-t)
    del c
    r["replay"]=replay(k,r,inputs,want,phases,cb or {},seed)
    assert r["replay"]["value_errors"]==r["replay"]["phase_errors"]==0
    (out/(name+".json")).write_text(json.dumps(r,indent=2)+"\n")
    print(name,r["official_qubits"],r["official_native_instructions"],r["official_toffoli_like"],r["official_reaction_depth"],r["replay"]["seconds"],flush=True)
    return r

def projected(out,delta_only=False):
    rng=Random(464810);xs=[rng.randrange(1<<60) for _ in range(128)]
    masks=[rng.randrange(1<<24) for _ in xs];masks[:3]=[0,1,(1<<24)-1]
    cb={j:sum(((m>>j)&1)<<i for i,m in enumerate(masks)) for j in range(24)}
    _,rv=dual_tables(12);expected=[]
    for x,m in zip(xs,masks):
        p=R.kmul(x&((1<<24)-1),(x>>24)&((1<<24)-1))
        v=R.F.mul(rv[m&4095],p&4095)^R.F.mul(rv[m>>12],p>>12)
        expected.append(x^(v<<48))
    arg=(tuple(range(24)),tuple(range(24,48)),tuple(range(48,60)),tuple(range(24)),60)
    rows=[]
    for name,g in (("r45",R.projected_product),("r46",projected_product84)):
        policies=(("memo_delta",64,"delta64"),("memo_delta",256,"delta256")) if delta_only else tuple((x,64,x) for x in ("direct","accumulate","memo"))
        for mode,slots,label in policies:
            b=R.Emitter();b.cbit=24
            rows.append(run(out,"projection-"+name+"-"+label,g(b,*arg),61,mode,xs,expected,cb=cb,cache_slots=slots))
    return rows

def roots(out):
    rng=Random(464813);n=4096
    # Every locator word, with nonzero root mask controls; batch large but
    # root kernel very small. Runtime mask bits independent of q, r.
    xs=[];masks=[];want=0
    for q in range(n):
        r=rng.randrange(4096);mask=rng.randrange(4096)
        if q==0:r=1;mask=1
        xs.append(q|(r<<12));masks.append(mask);want|=(int(q==0)*((r&mask).bit_count()%2))<<q
    cb={j:sum(((m>>j)&1)<<i for i,m in enumerate(masks)) for j in range(12)}
    b=R.Emitter();b.cbit=12
    return run(out,"root-mark",root_mark(b,tuple(range(12)),tuple(range(12,24)),tuple(range(12)),tuple(range(24,35))),35,"memo",xs,xs,want,cb=cb)

def extraction(out,m,n,mode="memo",arms=("r45","r46")):
    rng=Random(464812);xs=[];ys=[];rows=[];refused=0
    while len(xs)<n:
        err={R.F.anti[j]:rng.randrange(1,4096) for j in rng.sample(range(4095),m)}
        S=synd(err,m)
        try:exact,heads,c,*_=R.direct_error_values(S,False)
        except (ValueError,AssertionError):refused+=1;continue
        assert exact==err
        xs.append(sum(v<<(i*12) for i,v in enumerate(S)));ys.append(sum(v<<(i*24) for i,v in enumerate(heads))|(c<<(24*m)))
    (out/f"extraction-m{m}-panel.json").write_text(json.dumps(dict(seed=464812,m=m,refused=refused,input_hex=[hex(x) for x in xs],expected_hex=[hex(x) for x in ys]),indent=2)+"\n")
    for name,proj in (("r45",None),("r46",projected_product84)):
        if name not in arms:continue
        for direction in (False,True):
            b=R.Emitter();start,want=(ys,xs) if direction else (xs,ys)
            rows.append(run(out,f"extract-m{m}-{name}-{'rev' if direction else 'fwd'}",R.extract_gates(m,b,direction,fast=True,projector=proj),24*m+49,mode,start,want,seed=464814+direction))
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument("out",type=Path);a.add_argument("--full",action="store_true");a.add_argument("--full-arm",choices=["r45","r46","both"],default="both");a.add_argument("--small",action="store_true");a.add_argument("--delta-only",action="store_true");args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    info={"kickmix_sha256":sha(km.__file__),"scope":"literal official KMB modules, not full DQI decoder"}
    if args.delta_only:info["projection_delta"]=projected(args.out,True)
    elif args.small or not args.full:info.update(projection=projected(args.out),root=roots(args.out),extraction_small=extraction(args.out,2,64))
    if args.full:info["extraction_full"]=extraction(args.out,35,64,arms=("r45","r46") if args.full_arm=="both" else (args.full_arm,))
    (args.out/("full-summary.json" if args.full else "delta-summary.json" if args.delta_only else "small-summary.json")).write_text(json.dumps(info,indent=2)+"\n")
if __name__=="__main__":main()
