"""Integrated learned-plan -> independently verified rational program -> active discovery.

The finite library is generated from verified model outputs, not the hidden law.
Search is recurrent; persistent memory holds only rechecked known-spec primitives.
The exact independent expression oracle is used to validate primitive semantics
and to supply observations of hidden compositions; it is not the proposer.
"""
import argparse,hashlib,itertools,json,random,time
from pathlib import Path
from fractions import Fraction
from collections import Counter
import numpy as np
import sympy as sp
import torch
import stem_advanced_curriculum as c
import stem_advanced_canonical as canonical

TASKS=("triangle","variance","tangent","kinetic","vertex","density","complement","spring")
OPS=("+","-","*","/")
VERSION="gtc-integrated-rational-1"
X,Y,Z,W=sp.symbols("x y z w")
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def reference_expr(task,a,b):
    # Independent textbook rational formulas; deliberately not retrieved plans.
    if task=="triangle":return a*b/2
    if task=="variance":return (a-b)**2/4
    if task in ("tangent","density"):return a/b
    if task in ("kinetic","spring"):return a*b*b/2
    if task=="vertex":return -b/(2*a)
    if task=="complement":return 1-a/b
    raise ValueError("outside admitted primitive domain")
def symbolic(plan,roles,a,b):
    """Independent restricted algebraic proof of role-bound program syntax."""
    if len(roles)!=2 or not plan or plan[-1]!="EOS" or len(plan)>20:raise ValueError("plan")
    env=dict(zip(roles,(a,b)));stack=[]
    for token in plan[:-1]:
        if token in env:stack.append(env[token]);continue
        if token in ("0","1","2","3","4"):stack.append(sp.Integer(token));continue
        if token not in ("+","-","*","/","pow") or len(stack)<2:raise ValueError("syntax")
        right,left=stack.pop(),stack.pop()
        if token=="pow":
            if not right.is_Integer or not 0<=right<=8:raise ValueError("nonconstant power")
            val=left**int(right)
        elif token=="+":val=left+right
        elif token=="-":val=left-right
        elif token=="*":val=left*right
        else:
            if right==0:raise ValueError("zero divisor")
            val=left/right
        stack.append(val)
    if len(stack)!=1:raise ValueError("stack")
    val=sp.cancel(stack[0]);num,den=sp.fraction(val)
    if den==0 or val.has(sp.zoo,sp.nan):raise ValueError("undefined")
    if len(sp.Poly(num,a,b).terms())+len(sp.Poly(den,a,b).terms())>64:raise ValueError("complexity")
    return val
def cert(task,plan):
    roles=c.TASKS[task]["roles"]
    try:
        expr=symbolic(plan,roles,X,Y)
        if sp.cancel(expr-reference_expr(task,X,Y))!=0:return None
    except (ValueError,TypeError,sp.PolynomialError,ZeroDivisionError):return None
    # Rational identity is generic away from singularities; verify domain on all measured points below.
    return {"task":task,"plan":list(plan),"expression":str(expr),"roles":roles,"schema":VERSION}
class PlanMemory:
    """Bounded, model-pinned, proof-on-load verified primitive memory."""
    def __init__(self,model_id):
        self.model_id=model_id;self.items={};self.rejected=0
    def admit(self,task,plan):
        r=cert(task,plan)
        if r is None:self.rejected+=1;return False
        self.items[task]=r;return True
    def query(self,task):
        r=self.items.get(task)
        if r is None:return None
        check=cert(task,r["plan"])
        if check!=r:self.items.pop(task,None);self.rejected+=1;return None
        return r["plan"]
    def save(self,path):
        payload={"schema":VERSION,"model_id":self.model_id,"records":self.items}
        path.write_text(json.dumps({**payload,"digest":digest(payload)},indent=2)+"\n")
    @classmethod
    def load(cls,path,model_id):
        raw=json.loads(path.read_text());m=cls(model_id)
        payload={k:raw.get(k) for k in ("schema","model_id","records")}
        if raw.get("digest")!=digest(payload) or payload["schema"]!=VERSION or payload["model_id"]!=model_id:raise ValueError("memory integrity/version")
        if not isinstance(payload["records"],dict) or len(payload["records"])>len(TASKS):raise ValueError("memory domain")
        for task,r in payload["records"].items():
            if task not in TASKS or cert(task,r.get("plan",[]))!=r:raise ValueError("unverified memory record")
            m.items[task]=r
        return m
def task_rows():
    d=canonical.parts()["test"];first={}
    for row in d:
        if row[2] in TASKS and row[2] not in first:first[row[2]]=row
    return [first[t] for t in TASKS]
def primitives(model,predict,model_id,cachefile):
    m=PlanMemory(model_id);rows=task_rows();start=time.perf_counter()
    plans=predict(model,rows);assert len(plans)==len(rows)
    for row,plan in zip(rows,plans):m.admit(row[2],plan)
    elapsed=time.perf_counter()-start;m.save(cachefile);cold=PlanMemory.load(cachefile,model_id)
    before=time.perf_counter();retrieved={t:cold.query(t) for t in TASKS};replay=time.perf_counter()-before
    return retrieved,{"admitted":len(m.items),"rejected":m.rejected,"plan_generation_and_proof_seconds":elapsed,"verified_memory_lookup_seconds":replay,"memory_sha256":sha(cachefile),"stored_plan_tokens":sum(len(r["plan"]) for r in cold.items.values()),"memory_bytes":cachefile.stat().st_size,"plans":retrieved}
def op(o,a,b):
    if o=="+":return a+b
    if o=="-":return a-b
    if o=="*":return a*b
    if o=="/":return a/b
    raise ValueError("op")
def candidate_key(f,g,o,plans):
    if plans is None:
        a=reference_expr(f,X,Y);b=reference_expr(g,Z,W)
    else:
        a=symbolic(plans[f],c.TASKS[f]["roles"],X,Y);b=symbolic(plans[g],c.TASKS[g]["roles"],Z,W)
    return str(sp.cancel(op(o,a,b)))
def library(plans=None):
    if plans is not None and (set(plans)!=set(TASKS) or any(v is None for v in plans.values())):return {}
    # Library domain is fixed; a missing verified primitive requires abstention.
    out={}
    for f,g,o in itertools.product(TASKS,TASKS,OPS):
        key=candidate_key(f,g,o,plans)
        out.setdefault(key,(f,g,o))
    return out
def numeric_primitive(task,pair,plans):
    roles=dict(zip(c.TASKS[task]["roles"],pair))
    return c.reference(task,roles) if plans is None else c.execute(plans[task],roles)
def numeric(code,p,plans):
    f,g,o=code
    try:
        a=numeric_primitive(f,p[:2],plans);b=numeric_primitive(g,p[2:],plans)
        if a is None or b is None:return None
        return op(o,a,b)
    except ZeroDivisionError:return None
def make_points(seed,n,exclude=()):
    rng=random.Random(seed);seen=set(exclude);points=[]
    while len(points)<n:
        a,b=sorted(rng.sample(range(2,31),2));x,y=sorted(rng.sample(range(2,31),2));p=(a,b,x,y)
        if p not in seen:seen.add(p);points.append(p)
    return points
def table(lib,points,plans):
    out={}
    # Precompute each admitted primitive value once for each side; reuse exact arithmetic.
    left={f:[numeric_primitive(f,p[:2],plans) for p in points] for f in TASKS}
    right={g:[numeric_primitive(g,p[2:],plans) for p in points] for g in TASKS}
    for k,(f,g,o) in lib.items():
        vals=[]
        for a,b in zip(left[f],right[g]):
            try:vals.append(op(o,a,b) if a is not None and b is not None else None)
            except ZeroDivisionError:vals.append(None)
        out[k]=tuple(vals)
    return out
def discover(tab,truth,initial,policy,cap=4):
    # Finite-library inference: do not certify ambiguous or inconsistent worlds.
    obs=dict(initial);alive=[k for k,v in tab.items() if all(v[i]==y for i,y in obs.items())]
    history=[];choices=0
    while len(alive)>1 and choices<cap:
        scores=[]
        for i in range(len(truth)):
            if i in obs:continue
            groups=Counter(tab[k][i] for k in alive)
            if len(groups)>1:scores.append((max(groups.values()),i))
        if not scores:break
        i=min(scores)[1] if policy=="minimax" else min(i for _,i in scores)
        obs[i]=truth[i];choices+=1;alive=[k for k in alive if tab[k][i]==obs[i]]
        history.append({"point_index":i,"remaining":len(alive)})
    return {"status":"verified_unique_within_library" if len(alive)==1 else "abstain_ambiguous" if alive else "abstain_inconsistent","key":alive[0] if len(alive)==1 else None,"queries":choices,"history":history}
def panel(plans=None,stress=False):
    start=time.perf_counter();lib=library(plans);ref=library(None);keys=sorted(ref)
    if not lib:return {"library_complete":False,"verified":0,"cases":64,"abstained_missing_primitive":64}
    # Independent exact canonical algebra verifies complete registered candidate set.
    assert set(lib)==set(ref)
    initial=[(2,3,2,3),(3,4,3,4)]
    if stress:
        # Explicit restricted-instrument schedule, independent other hidden laws;
        # correlated early probes followed by independently variable probes.
        early=[(a,b,a,b) for a,b in [(2,4),(2,5),(3,5),(4,6),(4,8),(5,7),(6,9),(3,9)]]
        early+= [(a,b,2,3) for a,b in [(2,5),(3,8),(4,7),(6,11)]]
        pts=initial+early+make_points(261295,18,initial+early)
    else:pts=initial+make_points(261292,24,initial)
    held=make_points(261296 if stress else 261293,12,pts)
    ref_tab=table(ref,pts,None);tab=table(lib,pts,plans);assert ref_tab==tab
    ref_held=table(ref,held,None);held_tab=table(lib,held,plans);assert ref_held==held_tab
    rng=random.Random(261294);original=rng.sample(keys,64)
    sample=random.Random(261297).sample([k for k in keys if k not in original],64) if stress else original
    res={}
    for policy in ("first","minimax"):
        t=time.perf_counter();rows=[]
        for k in sample:
            truth=ref_tab[k];r=discover(tab,truth,[(0,truth[0]),(1,truth[1])],policy)
            r["correct"]=r["key"]==k;r["heldout_exact"]=r["key"] is not None and held_tab[r["key"]]==ref_held[k]
            if r["key"] is not None:assert r["correct"] and r["heldout_exact"]
            rows.append(r)
        res[policy]={"cases":len(rows),"verified":sum(r["correct"] for r in rows),"abstained":sum(r["key"] is None for r in rows),"wrong":sum(r["key"] not in (None,k) for r,k in zip(rows,sample)),"extra_queries":sum(r["queries"] for r in rows),"max_extra_queries":max(r["queries"] for r in rows),"independent_heldout_checks":sum(12*r["heldout_exact"] for r in rows),"seconds":time.perf_counter()-t}
    # Out-of-library observation and deliberately unresolved prefix.
    neg=[]
    for k in sample[:16]:
        truth=ref_tab[k];badval=Fraction(10**12)+Fraction(rng.randint(1,999))
        r=discover(tab,truth,[(0,badval)],"minimax");assert r["status"]=="abstain_inconsistent"
        neg.append(r["status"])
    groups=Counter(v[0] for v in tab.values());amb=[k for k,v in tab.items() if groups[v[0]]>1][:16]
    assert len(amb)==16
    for k in amb:assert discover(tab,ref_tab[k],[(0,ref_tab[k][0])],"minimax",0)["status"]=="abstain_ambiguous"
    return {"library_complete":True,"syntax_candidates":len(TASKS)**2*4,"distinct_rational_classes":len(lib),"fresh_hidden_compositions":len(sample),"restricted_probe_stress":stress,"independent_inconsistent_controls":len(neg),"independent_ambiguous_controls":len(amb),"policies":res,"seconds":time.perf_counter()-start,"panel_sha256":digest({"hidden":sample,"points":pts,"held":held})}
def load_old(mode,seed):
    p=ROOT/f"benchmarks/data/stem-advanced-canonical-checkpoints/stem-advanced-{mode}-{seed}.npz";m=c.PlanTransformer(mode)
    with np.load(p) as a:m.load_state_dict({k:torch.from_numpy(a[k]) for k in a.files})
    return m,sha(p)
def integrated(work,adapt=None):
    work.mkdir(parents=True,exist_ok=True);results={"scope":"Verified finite compositional rational scientific discovery from model-proposed primitive programs. No new physical law or arbitrary language/STEM claim. Complete library gate, independent rational identity and exact observations; two unseen composed operands, adaptive measurements. Memory strictly known-spec primitive proofs, not test answers.","symbolic_reference":panel(),"symbolic_stress":panel(stress=True),"models":{}}
    for seed in (261247,261248):
        for mode in ("hybrid","classical"):
            key=f"original_{mode}_{seed}";m,h=load_old(mode,seed)
            p,stats=primitives(m,c.predict,h,work/f"{key}.json")
            results["models"][key]={"primitive_memory":stats,"discovery":panel(p),"restricted_probe_stress":panel(p,stress=True)};print(key,stats["admitted"],results["models"][key]["discovery"].get("policies"),flush=True)
    if adapt:
        from axiom_gtc.stem_geometric_adaptive import load_plan_model,generate_plan
        for key,row in adapt.items():
            path=Path(row["checkpoint"]);config=row["config"];m=load_plan_model(path,config)
            def predict(m,rows):return [generate_plan(m,x[0],c.TOKENS,canonicalize=True) for x in rows]
            h=digest({"checkpoint_sha256":sha(path),"config":config})
            p,stats=primitives(m,predict,h,work/f"{key}.json")
            results["models"][key]={"primitive_memory":stats,"discovery":panel(p),"restricted_probe_stress":panel(p,stress=True)};print(key,stats["admitted"],results["models"][key]["discovery"].get("policies"),flush=True)
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--work",required=True,type=Path);p.add_argument("--adaptive-config",type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=integrated(a.work,json.loads(a.adaptive_config.read_text()) if a.adaptive_config else None);a.out.write_text(json.dumps(r,indent=2)+"\n")
