"""Train a causal quantum-hybrid to emit executable STEM operation plans."""
import argparse,hashlib,json,math,random,time
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from axiom_gtc.hybrid_quantum_transformer import Block
from axiom_gtc.sparse_causal_quantum_ffn import SparseCausalQuantumFFN

# Task, domain, reordered keyword prompts, argument roles, canonical postfix plan.
SPECS=[
("derivative","calculus","first derivative monomial","coef power point","coef power * point power 1 - pow *"),
("second_derivative","calculus","second derivative monomial","coef power point","coef power * power 1 - * point power 2 - pow *"),
("integral","calculus","definite integral monomial","coef power bound","coef bound power 1 + pow * power 1 + /"),
("chain","calculus","chain derivative square","slope offset point","2 slope * slope point * offset + *"),
("partial","calculus","partial derivative product","coef point other","2 coef * point * other *"),
("line_slope","geometry","coordinate line slope","xone yone xtwo ytwo","ytwo yone - xtwo xone - /"),
("distance_sq","geometry","coordinate squared distance","xone yone xtwo ytwo","xtwo xone - 2 pow ytwo yone - 2 pow +"),
("triangle","geometry","triangle area baseheight","base height","base height * 2 /"),
("trapezoid","geometry","trapezoid area parallels","sideone sidetwo height","sideone sidetwo + height * 2 /"),
("sphere","geometry","sphere volume overpi","radius","4 radius 3 pow * 3 /"),
("linear_root","algebra","linear equation root","coef offset target","target offset - coef /"),
("discriminant","algebra","quadratic discriminant compute","quad lin constant","lin 2 pow 4 quad * constant * -"),
("determinant","linear_algebra","matrix determinant two","aa ab ba bb","aa bb * ab ba * -"),
("dot","linear_algebra","vector inner product","aa ab ba bb","aa ba * ab bb * +"),
("independent_probability","probability","joint independent probability","numone denone numtwo dentwo","numone denone / numtwo dentwo / *"),
("complement","probability","event complement probability","numone denone","1 numone denone / -"),
("mean","statistics","sample mean three","aa ab ba","aa ab + ba + 3 /"),
("variance","statistics","population variance two","aa ab","aa ab - 2 pow 4 /"),
("remainder","number_theory","integer remainder modulo","dividend divisor","dividend divisor mod"),
("gcd","number_theory","greatest common divisor","aa ab","aa ab gcd"),
("choose_two","discrete","pair combinations choose","count","count count 1 - * 2 /"),
("permute_three","discrete","ordered arrangements three","count","count count 1 - * count 2 - *"),
("tangent","trigonometry","righttriangle tangent ratio","opposite adjacent","opposite adjacent /"),
("vertex","optimization","quadratic vertex minimizer","quad lin","0 lin - 2 quad * /"),
("euler","differential_equations","explicit euler step","state step rate","state step rate * +"),
("kinetic","physics","kinetic energy massspeed","mass velocity","mass velocity 2 pow * 2 /"),
("spring","physics","elastic energy spring","spring displacement","spring displacement 2 pow * 2 /"),
("heat","physics","thermal energy temperaturechange","mass capacity delta","mass capacity * delta *"),
("density","physics","material density massvolume","mass volume","mass volume /"),
("gas","physics","ideal gas pressure","moles gasconstant temperature volume","moles gasconstant * temperature * volume /"),
]
TASKS={a:{"domain":b,"words":c.split(),"roles":d.split(),"plan":e.split()} for a,b,c,d,e in SPECS}
OPS={"+","-","*","/","pow","mod","gcd"}
SLOTS=[f"slot{i}" for i in range(64)]
TOKENS=sorted({t for v in TASKS.values() for k in ("words","roles","plan") for t in v[k]}|{v["domain"] for v in TASKS.values()}|OPS|set(SLOTS)|{"PAD","EOS","given","solve","task"})
IDX={t:i for i,t in enumerate(TOKENS)};PAD=IDX["PAD"];EOS=IDX["EOS"]
L=40;B=24;EPOCHS=25
def mapping(rng,roles,used):
    while True:
        t=tuple(rng.sample(SLOTS,len(roles)))
        if t not in used:used.add(t);return dict(zip(roles,t))
def dataset():
    rng=random.Random(261247);out={k:[] for k in ("train","validation","test")}
    for task,v in TASKS.items():
        used=set();w=v["words"]
        for split,n,orders in (("train",30,[(0,1,2),(1,0,2)]),("validation",8,[(2,0,1)]),("test",12,[(2,1,0)])):
            for _ in range(n):
                bind=mapping(rng,v["roles"],used);pairs=list(bind.items());rng.shuffle(pairs)
                for order in orders:
                    prompt=["task",v["domain"]]+[w[i] for i in order]+["given"]+[t for role,slot in pairs for t in (slot,role)]+["solve"]
                    # Emit role-based plans; slot bindings are resolved by the executor.
                    answer=v["plan"]+["EOS"]
                    assert len(prompt)+len(answer)<=L+1
                    out[split].append((prompt,answer,task,bind))
    return out

class PlanTransformer(nn.Module):
    def __init__(self,mode):
        super().__init__();d=48
        self.mode=mode;self.token=nn.Embedding(len(TOKENS),d);self.position=nn.Embedding(L,d)
        self.block1=Block(d,4,nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,d)))
        self.block2=Block(d,4,nn.Identity());self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,len(TOKENS))
        self.block2.ffn=SparseCausalQuantumFFN(d,4) if mode=="hybrid" else nn.Sequential(nn.Linear(d,10),nn.GELU(),nn.Linear(10,d))
    def forward(self,t):
        if t.ndim!=2 or t.shape[1]>L or t.numel()>1024:raise ValueError("context bound")
        x=self.token(t)+self.position(torch.arange(t.shape[1],device=t.device))[None,:,:]
        return self.head(self.norm(self.block2(self.block1(x))))

def tensors(rows):
    x=torch.full((len(rows),L),PAD,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(prompt,answer,*_) in enumerate(rows):
        seq=torch.tensor([IDX[t] for t in prompt+answer]);x[i,:len(seq)-1]=seq[:-1];y[i,len(prompt)-1:len(seq)-1]=seq[len(prompt):]
    return x,y

@torch.no_grad()
def val_nll(m,rows):
    m.eval();x,y=tensors(rows);total=0.;n=0
    for i in range(0,len(x),B):
        yy=y[i:i+B];z=m(x[i:i+B]);total+=float(F.cross_entropy(z.reshape(-1,len(TOKENS)),yy.flatten(),ignore_index=-100,reduction="sum"));n+=int((yy!=-100).sum())
    return total/n

@torch.no_grad()
def predict(m,rows):
    m.eval();out=[]
    for lo in range(0,len(rows),B):
        r=rows[lo:lo+B];x=torch.full((len(r),L),PAD,dtype=torch.long)
        pos=torch.tensor([len(row[0])-1 for row in r]);done=[False]*len(r);outs=[[] for _ in r]
        for i,row in enumerate(r):x[i,:len(row[0])]=torch.tensor([IDX[t] for t in row[0]])
        for step in range(20):
            ix=pos+step
            if int(ix.max())>=L:break
            nxt=m(x)[torch.arange(len(r)),ix].argmax(-1)
            for i,k in enumerate(nxt.tolist()):
                if not done[i]:
                    outs[i].append(TOKENS[k]);done[i]=(k==EOS)
                    if ix[i]+1<L:x[i,ix[i]+1]=k
            if all(done):break
        out.extend(outs)
    return out

def values(task,rng,large=False):
    r={k:rng.randint(2,20 if large else 8) for k in TASKS[task]["roles"]}
    if "power" in r:r["power"]=rng.randint(2,6)
    if task in ("line_slope","distance_sq") and r["xone"]==r["xtwo"]:r["xtwo"]+=1
    if task in ("independent_probability","complement"):
        r["numone"]=rng.randint(0,r["denone"])
        if "numtwo" in r:r["numtwo"]=rng.randint(0,r["dentwo"])
    return r

def bind_values(prompt,slots):
    """Parse explicit role-to-slot pairs; no task-specific formula lookup."""
    begin=prompt.index("given")+1;end=prompt.index("solve");fields=prompt[begin:end]
    if len(fields)%2:raise ValueError("unpaired role")
    roles={}
    for slot,role in zip(fields[::2],fields[1::2]):
        if slot not in slots or role in roles:raise ValueError("invalid binding")
        roles[role]=slots[slot]
    return roles

def execute(plan,roles):
    """Independent Fraction executable syntax oracle; no task name supplied."""
    if not plan or plan[-1]!="EOS" or len(plan)>20:return None
    stack=[]
    try:
        for t in plan[:-1]:
            if t in roles:stack.append(Q(roles[t]));continue
            if t in ("0","1","2","3","4"):stack.append(Q(int(t)));continue
            if t not in OPS or len(stack)<2:return None
            b,a=stack.pop(),stack.pop()
            if t=="+":v=a+b
            elif t=="-":v=a-b
            elif t=="*":v=a*b
            elif t=="/":v=a/b
            elif t=="pow":
                if b.denominator!=1 or not 0<=b<=8:return None
                v=a**int(b)
            elif t in ("mod","gcd"):
                if a.denominator!=1 or b.denominator!=1 or a<0 or b<=0:return None
                v=Q(int(a)%int(b) if t=="mod" else math.gcd(int(a),int(b)))
            if v.numerator.bit_length()>128 or v.denominator.bit_length()>128:return None
            stack.append(v)
        return stack[0] if len(stack)==1 else None
    except (ZeroDivisionError,OverflowError):return None

def reference(task,r):
    # Independent formula, not the predicted plan or interpreter.
    q={k:Q(v) for k,v in r.items()};g=lambda k:q[k]
    if task=="derivative":return g("coef")*g("power")*g("point")**int(g("power")-1)
    if task=="second_derivative":return g("coef")*g("power")*(g("power")-1)*g("point")**int(g("power")-2)
    if task=="integral":return g("coef")*g("bound")**int(g("power")+1)/(g("power")+1)
    if task=="chain":return 2*g("slope")*(g("slope")*g("point")+g("offset"))
    if task=="partial":return 2*g("coef")*g("point")*g("other")
    if task=="line_slope":return (g("ytwo")-g("yone"))/(g("xtwo")-g("xone"))
    if task=="distance_sq":return (g("xtwo")-g("xone"))**2+(g("ytwo")-g("yone"))**2
    if task=="triangle":return g("base")*g("height")/2
    if task=="trapezoid":return (g("sideone")+g("sidetwo"))*g("height")/2
    if task=="sphere":return Q(4,3)*g("radius")**3
    if task=="linear_root":return (g("target")-g("offset"))/g("coef")
    if task=="discriminant":return g("lin")**2-4*g("quad")*g("constant")
    if task=="determinant":return g("aa")*g("bb")-g("ab")*g("ba")
    if task=="dot":return g("aa")*g("ba")+g("ab")*g("bb")
    if task=="independent_probability":return g("numone")*g("numtwo")/(g("denone")*g("dentwo"))
    if task=="complement":return 1-g("numone")/g("denone")
    if task=="mean":return (g("aa")+g("ab")+g("ba"))/3
    if task=="variance":
        mean=(g("aa")+g("ab"))/2;return ((g("aa")-mean)**2+(g("ab")-mean)**2)/2
    if task=="remainder":return Q(r["dividend"]%r["divisor"])
    if task=="gcd":return Q(math.gcd(r["aa"],r["ab"]))
    if task=="choose_two":return Q(math.comb(r["count"],2))
    if task=="permute_three":return Q(math.perm(r["count"],3))
    if task=="tangent":return g("opposite")/g("adjacent")
    if task=="vertex":return -g("lin")/(2*g("quad"))
    if task=="euler":return g("state")+g("step")*g("rate")
    if task=="kinetic":return g("mass")*g("velocity")**2/2
    if task=="spring":return g("spring")*g("displacement")**2/2
    if task=="heat":return g("mass")*g("capacity")*g("delta")
    if task=="density":return g("mass")/g("volume")
    if task=="gas":return g("moles")*g("gasconstant")*g("temperature")/g("volume")
    raise ValueError(task)

def evaluate(m,rows):
    preds=predict(m,rows);rng=random.Random(261248);domains={};samples={};taskstats={}
    for row,p in zip(rows,preds):
        prompt,answer,task,bindings=row;domain=TASKS[task]["domain"]
        vals=[values(task,rng,large=True) for _ in range(3)]
        actual=[execute(p,bind_values(prompt,{bindings[k]:value for k,value in v.items()})) for v in vals];expected=[reference(task,v) for v in vals]
        success=actual==expected
        for d in (domains.setdefault(domain,{"problems":0,"plan_exact":0,"all_three_exact":0,"individual_exact":0,"individual_total":0}),taskstats.setdefault(task,{"problems":0,"plan_exact":0,"all_three_exact":0,"individual_exact":0,"individual_total":0})):
            d["problems"]+=1;d["plan_exact"]+=p==answer;d["all_three_exact"]+=success;d["individual_exact"]+=sum(a==b for a,b in zip(actual,expected));d["individual_total"]+=3
        if success and task not in samples:samples[task]={"plan":p,"roles":vals[0],"expected":str(expected[0]),"prompt":prompt}
    return {"domains":domains,"tasks":taskstats,"successful_samples":samples}

def fit(mode,seed,parts,outdir):
    torch.manual_seed(seed);m=PlanTransformer(mode);opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    x,y=tensors(parts["train"]);rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;steps=0;best=float("inf");state=None;history=[]
    for epoch in range(1,EPOCHS+1):
        m.train()
        for ids in torch.randperm(len(x),generator=rng).split(B):
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=m(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(TOKENS)),y[ids].flatten(),ignore_index=-100)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
        val=val_nll(m,parts["validation"]);history.append({"epoch":epoch,"steps":steps,"validation_nll":val,"seconds":elapsed})
        if val<best:best=val;state={k:v.detach().clone() for k,v in m.state_dict().items()};best_epoch=epoch
        if epoch==1 or epoch%5==0:print(mode,seed,epoch,round(elapsed,2),round(best,5),flush=True)
    m.load_state_dict(state);path=outdir/f"stem-advanced-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    return {"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_epoch":best_epoch,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"test":evaluate(m,parts["test"])}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    parts=dataset()
    result={"scope":"Synthetic controlled mathematical plan generation: 30 known task families across 12 domains, heldout argument binding and reordered keyword prompts. Model predicts executable role-based postfix programs; numeric values supplied separately after generation. Independent formula reference and three fresh numerical assignments. Not proof discovery, general natural-language STEM, or quantum advantage.","tasks":TASKS,"vocab":TOKENS,"sizes":{k:len(v) for k,v in parts.items()},"data_sha256":hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest(),"seeds":{}}
    print("TASKS",len(TASKS),result["sizes"],"vocab",len(TOKENS),flush=True)
    for seed in (261247,261248):
        result["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            result["seeds"][str(seed)][mode]=fit(mode,seed,parts,a.checkpoint_dir);a.out.write_text(json.dumps(result,indent=2)+"\n")
