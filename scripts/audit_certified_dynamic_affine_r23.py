"""Independent high-precision and density-channel audits for R23."""
import argparse,json,random,math
from pathlib import Path
import numpy as np
import mpmath as mp
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.certified_dynamic_circuit import replay_dynamic,dynamic_observable_cone
from axiom_gtc.continuous_heisenberg import compile_continuous,PhaseAngle
from benchmark_continuous_heisenberg_r21 import mp_reference
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/"tests"))
from test_certified_dynamic_r23 import density_reference,density_expectation

def high_precision():
    mp.mp.dps=75;r=random.Random(92123);count=0;max_d=max_e=0.;refused=0;dense_pass=0
    for _ in range(12):
        n=4;ops=[]
        for i in range(24):
            k=r.randrange(5)
            if k==0:ops.append(("H",r.randrange(n)))
            elif k==1:ops.append(("CX",*r.sample(range(n),2)))
            elif k==2:ops.append(("S",r.randrange(n)))
            else:ops.append(("R",r.randrange(16),r.randrange(16),PhaseAngle.pi(r.randrange(-12,13),17) if r.random()<.5 else r.uniform(-2,2)))
        b=r.randrange(16);p=compile_continuous(n,ops);v=mp_reference(n,ops,b)
        labels=[(r.randrange(16),r.randrange(16)) for i in range(6)]
        for cap in (4,16):
            s=prepare_affine(p,basis=b,max_coefficients=cap)
            for x,z in labels:
                ref=mp.re(mp.fsum(mp.conj(v[i^x])*v[i]*mp.mpc((1j)**((x&z).bit_count()%4))*
                             (-1 if (i&z).bit_count()&1 else 1) for i in range(len(v))))
                got=s.expectation(x,z)
                assert mp.mpf(got["lower"])-mp.mpf("1e-65")<=ref<=mp.mpf(got["upper"])+mp.mpf("1e-65")
                count+=1
                if cap==16:
                    assert got["admitted"];dense_pass+=1
                    max_d=max(max_d,got["diameter"]);max_e=max(max_e,float(abs(mp.mpf(got["estimate"])-ref)))
                if not got["admitted"]:refused+=1
    return {"high_precision_checks":count,"dense_admitted":dense_pass,"safe_refusals":refused,
            "decimal_digits":mp.mp.dps,"max_dense_diameter":max_d,"max_dense_error":max_e}

def compare_case(name,n,clbits,ops,labels,requested_classical,basis=0):
    reference=density_reference(n,clbits,ops,basis)
    raw=replay_dynamic(n,clbits,ops,basis=basis,max_coefficients=65536)
    cone=dynamic_observable_cone(n,clbits,ops,[(x,z) for x,z,c in labels],classical_mask=requested_classical)
    opt=replay_dynamic(n,clbits,cone["program"],basis=basis,max_coefficients=65536)
    assert raw.refusal is None and opt.refusal is None
    values=[]
    for x,z,c in labels:
        a=density_expectation(reference,n,x,z,c)
        r=raw.expectation(x,z,classical_mask=c);o=opt.expectation(x,z,classical_mask=c)
        for t in (r,o):
            assert t["admitted"] and t["lower"]-2e-12<=a<=t["upper"]+2e-12
        values.append({"observable":[x,z,c],"reference":float(a),"raw":r,"optimized":o})
    for k in range(1<<clbits):
        if k&~requested_classical:continue
        ref=sum(np.trace(rho).real for bits,rho in reference.items() if bits&requested_classical==k)
        if requested_classical==0:continue
        for r in (raw,opt):
            p=r.probability(requested_classical,k)
            assert p["lower"]-2e-12<=ref<=p["upper"]+2e-12
    return {"name":name,"wires":n,"classical_bits":clbits,"instructions":len(ops),"optimized_instructions":len(cone["program"]),
            "removed":cone["removed"],"raw_peak_coefficients":raw.peak_coefficients,"optimized_peak_coefficients":opt.peak_coefficients,
            "values":values}

def dynamic_panel():
    rows=[];rng=random.Random(9233)
    for seed in range(3):
        θ=rng.uniform(-1.5,1.5);φ=rng.uniform(-1.5,1.5)
        ops=[("RY",0,θ),("RZ",0,φ),("H",1),("CX",1,2),("CX",0,1),("H",0),
             ("M",0,0),("M",1,1),("IF",1,1,("X",2)),("IF",0,1,("Z",2)),
             ("RESET",0),("RESET",1),("RX",0,.92)]
        rows.append(compare_case("teleportation",3,2,ops,[(4,0,0),(0,4,0),(4,4,0),(0,0,1),(0,0,2),(4,0,3)],3))
    θ=.71
    for location in (-1,0,1,2):
        ops=[("RY",0,θ),("CX",0,1),("CX",0,2)]
        if location>=0:ops.append(("X",location))
        ops.extend([("CX",0,3),("CX",1,3),("CX",1,4),("CX",2,4),("M",3,0),("M",4,1),
                    ("IF_MASK",3,1,("X",0)),("IF_MASK",3,3,("X",1)),("IF_MASK",3,2,("X",2)),
                    ("CX",0,2),("CX",0,1),("RESET",3),("RESET",4)])
        row=compare_case(f"repetition_X_error_{location}",5,2,ops,[(1,0,0),(0,1,0),(1,1,0),(0,0,1),(0,0,2),(0,0,3)],3)
        assert abs(row["values"][0]["reference"]-math.sin(θ))<1e-12
        assert abs(row["values"][1]["reference"]-math.cos(θ))<1e-12
        rows.append(row)
    for seed in range(3):
        n=4;ops=[("H",0),("CX",0,1),("RESET",1)]
        for j in range(18):
            op=rng.randrange(6)
            if op==0:ops.append(("H",rng.randrange(n)))
            elif op==1:ops.append(("CX",*rng.sample(range(n),2)))
            elif op==2:ops.append(("M",rng.randrange(n),rng.randrange(2)))
            elif op==3:ops.append(("RESET",rng.randrange(n)))
            elif op==4:ops.append(("IF",rng.randrange(2),rng.randrange(2),("RY",rng.randrange(n),rng.uniform(-1,1))))
            else:ops.append(("R",rng.randrange(16),rng.randrange(16),rng.uniform(-1,1)))
        labels=[(rng.randrange(16),rng.randrange(16),rng.randrange(4)) for i in range(6)]
        rows.append(compare_case("random_dynamic",n,2,ops,labels,3,basis=rng.randrange(16)))
    hard=replay_dynamic(8,8,[("H",i) for i in range(8)]+[("M",i,i) for i in range(8)],max_coefficients=512)
    assert hard.refusal and not hard.expectation(0,1)["admitted"]
    return {"cases":rows,"checked_joint_moments":sum(len(r["values"])*2 for r in rows),
            "resource_negative":{"reason":hard.refusal,"peak_coefficients":hard.peak_coefficients},
            "scope":"bounded dynamic channels and feed-forward, independent density matrix; repetition is known ideal bit-error correction, not new QEC or physical gate noise"}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out={"high_precision_affine":high_precision(),"dynamic":dynamic_panel()}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["high_precision_affine"])
    print("dynamic",len(out["dynamic"]["cases"]),out["dynamic"]["checked_joint_moments"],"removed",sum(r["removed"] for r in out["dynamic"]["cases"]),"instructions",sum(r["instructions"] for r in out["dynamic"]["cases"]))
