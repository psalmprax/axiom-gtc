"""Sparse rational symbolic discovery, robust fitting, and independent holdouts."""
import argparse,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

# Generated basis primitives, not supplied complete hidden equations.
def bank(x,real=False):
    x=np.asarray(x,float);u=x[:,0]
    names=["1","x","x^2","x^3","sin(x)","cos(x)","log(1+x)","sqrt(x)","1/(1+x)"]
    cols=[np.ones(len(u)),u,u*u,u**3,np.sin(u),np.cos(u),np.log1p(u),np.sqrt(u),1/(1+u)]
    rates=[.05,.1,.2,.4,.7,1.,1.5,2.,3.,5.,8.] if real else [1.]
    for r in rates:names.append(f"exp(-{r:g}*x)");cols.append(np.exp(-r*u))
    if x.shape[1]==2:
        v=x[:,1]
        names += ["z","z^2","x*z","sin(z)","cos(z)","exp(-z)","log(1+z)","sqrt(z)","1/(1+z)"]
        cols += [v,v*v,u*v,np.sin(v),np.cos(v),np.exp(-v),np.log1p(v),np.sqrt(v),1/(1+v)]
    return names,np.column_stack(cols)

def prediction(x,names,support,den,p,rate_idx=None,real=False):
    _,f=bank(x,real)
    a=np.asarray(p);n=len(support)
    v=f[:,support].copy()
    if rate_idx is not None:v[:,rate_idx]=np.exp(-a[-1]*x[:,0])
    numerator=v@a[:n]
    denominator=1. if den is None else 1+f[:,den]*a[n]
    if np.any(np.asarray(denominator)<.05) or not np.isfinite(numerator).all():return None
    y=numerator/denominator
    return y if np.isfinite(y).all() else None

def metric(y,p):
    if p is None:return {"rmse":None,"median_abs":None}
    d=np.asarray(y)-p
    return {"rmse":float(np.sqrt(np.mean(d*d))),"median_abs":float(np.median(abs(d)))}

def fit_search(train_x,train_y,val_x,val_y,real=False,robust=True,trim=False):
    names,F=bank(train_x,real);_,V=bank(val_x,real)
    y=np.asarray(train_y);vy=np.asarray(val_y)
    if len(y)<6 or len(vy)<3:return None,{"reason":"insufficient observations"}
    scale=max(float(np.std(y)),1e-8)
    dnames=["x","x^2"]+([] if real else ["z","z^2","x*z"])
    dens=[None]+[names.index(d) for d in dnames]
    maxnum=2 if real else 3
    # Rank by training-only residual and retain multiple candidates per size.
    buckets={};tested=0
    for n in range(1,maxnum+1):
        for support in itertools.combinations(range(len(names)),n):
            for den in dens:
                k=n+(den is not None)
                if len(y)<k+3:continue
                A=F[:,support] if den is None else np.column_stack((F[:,support],-y*F[:,den]))
                p,_,rank,_=np.linalg.lstsq(A,y,rcond=1e-9)
                tested+=1
                if rank!=k:continue
                d=1. if den is None else 1+p[n]*F[:,den]
                if np.any(np.asarray(d)<.05):continue
                py=F[:,support]@p[:n]/d
                if trim:
                    # Training-only least-trimmed refit; no validation/test samples.
                    for _ in range(2):
                        keep=np.argsort(abs(y-py),kind="stable")[:max(k+3,math.ceil(.85*len(y)))]
                        q,_,rk,_=np.linalg.lstsq(A[keep],y[keep],rcond=1e-9)
                        dd=1. if den is None else 1+q[n]*F[:,den]
                        if rk!=k or np.any(np.asarray(dd)<.05):break
                        p=q;py=F[:,support]@p[:n]/dd
                loss=metric(y,py)
                v=loss["median_abs" if robust else "rmse"]/scale
                if not math.isfinite(v):continue
                b=buckets.setdefault(k,[]);b.append((v,support,den,p))
    shortlist=[]
    for b in buckets.values():shortlist.extend(sorted(b,key=lambda t:t[0])[:12])
    scores=[]
    for _,support,den,p in shortlist:
        # Parameterize a single exponential atom when present, no supplied law.
        atoms=[j for j,i in enumerate(support) if names[i].startswith("exp(-") and names[i].endswith("*x)")]
        rate_idx=atoms[0] if real and len(atoms)==1 else None
        if rate_idx is not None:
            rate=float(names[support[rate_idx]].split("(-")[1].split("*")[0])
            p=np.r_[p,rate]
        def residual(q):
            got=prediction(train_x,names,support,den,q,rate_idx,real)
            if got is None:return np.full(len(y),1e4)
            return (got-y)/scale
        lo=np.full(len(p),-np.inf);hi=np.full(len(p),np.inf)
        if rate_idx is not None:lo[-1]=.001;hi[-1]=20.
        try:
            q=least_squares(residual,p,bounds=(lo,hi),loss="cauchy" if trim else ("soft_l1" if robust else "linear"),f_scale=.025,max_nfev=100).x
        except ValueError:continue
        val=prediction(val_x,names,support,den,q,rate_idx,real)
        errors=metric(vy,val)
        if errors["rmse"] is None:continue
        npar=len(q);v=errors["median_abs" if robust else "rmse"]/scale+.002*npar
        scores.append((v,support,den,q,rate_idx,errors))
    if not scores:return None,{"reason":"no stable model","tested":tested}
    v,support,den,q,rate_idx,errors=min(scores,key=lambda a:a[0])
    model={"features":[names[i] for i in support],"denominator":names[den] if den is not None else None,"support":list(support),"den":den,"params":q.tolist(),"rate_idx":rate_idx,"real":real,"nparams":len(q),"validation":errors,"scale":scale,"selection_score":v}
    alternative=next((x for x in sorted(scores,key=lambda a:a[0]) if (x[1],x[2])!=(support,den)),None)
    audit={"competing_structure":None,"score_gap":None,"structurally_ambiguous":False}
    if alternative is not None:
        av,aa,ad,aq,ari,ae=alternative
        audit={"competing_structure":{"features":[names[i] for i in aa],"denominator":names[ad] if ad is not None else None},"score_gap":av-v,"structurally_ambiguous":av-v<=.01}
    return model,{"tested":tested,"refined":len(scores),"admitted":errors["median_abs"]/scale<=.08,"ambiguity_audit":audit}

def predict(model,x):
    if model is None:return None
    names,_=bank(x,model["real"])
    return prediction(x,names,tuple(model["support"]),model["den"],model["params"],model["rate_idx"],model["real"])

def dense_baseline(tx,ty,vx,vy,xx,real=False):
    _,a=bank(tx,real);_,b=bank(vx,real);_,c=bank(xx,real)
    d=np.maximum(np.linalg.norm(a,axis=0),1e-8);a=a/d;b=b/d;c=c/d
    candidates=[]
    for lam in (1e-7,1e-5,1e-3,.01,.1,1):
        p=np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@ty)
        candidates.append((metric(vy,b@p)["rmse"],lam,p))
    _,l,p=min(candidates,key=lambda x:x[0]);return c@p,l

def hidden_laws():
    rng=np.random.default_rng(261240);r=[]
    names,_=bank(np.array([[1.,1.]]))
    # Draw independently from primitive atoms; no complete formulas supplied.
    families=[["1","x*z","z^2"],["x","sin(x)","exp(-z)"],["1","log(1+z)","x^2"],["z","cos(z)","x^3"],
              ["1","x","x*z"],["sqrt(x)","z^2","exp(-1*x)"],["1","sin(z)","1/(1+x)"],["x","z","x*z"]]
    for j,f in enumerate(families):
        coeff=rng.choice([-3.,-2.,-1.,1.,2.,3.],len(f));den=None if j<4 else names.index(["x","z","x^2","z^2"][j-4]);params=list(coeff)
        if den is not None:params.append(float(rng.choice([.2,.35,.5])))
        r.append({"support":[names.index(t) for t in f],"den":den,"params":params,"features":f,"denominator":names[den] if den is not None else None,"rate_idx":None,"real":False})
    return r

def randomized_panels():
    rng=np.random.default_rng(261241);results=[]
    for case,law in enumerate(hidden_laws()):
        x=rng.uniform(.15,4.0,(160,2));y=predict(law,x)
        tx0=x[:90];ty0=y[:90];vx=x[90:120];vy0=y[90:120];xx=x[120:];yy=y[120:]
        scale=max(np.std(ty0),1e-8)
        for condition in ("clean","noisy_missing","outliers_missing"):
            if condition=="clean":tx=tx0;ty=ty0;vy=vy0
            else:
                ids=np.sort(rng.choice(len(tx0),60,replace=False));tx=tx0[ids];ty=ty0[ids]+rng.normal(0,.015*scale,len(ids));vy=vy0+rng.normal(0,.015*scale,len(vy0))
                if condition=="outliers_missing":
                    bad=rng.choice(len(ty),9,replace=False);ty[bad]+=rng.choice([-1,1],9)*.6*scale
                    bad=rng.choice(len(vy),4,replace=False);vy[bad]+=rng.choice([-1,1],4)*.6*scale
            row={"case":case,"condition":condition,"hidden_features":law["features"],"hidden_denominator":law["denominator"],"hidden_params":law["params"],"train":len(tx),"validation":len(vx),"test":len(xx),"arms":{}}
            for robust in (True,False):
                m,receipt=fit_search(tx,ty,vx,vy,robust=robust);got=predict(m,xx);score=metric(yy,got)
                row["arms"]["robust" if robust else "ols"]={"model":m,"selection":receipt,"test":score,"relative_test_rmse":None if score["rmse"] is None else score["rmse"]/scale,"structure_exact":m is not None and set(m["features"])==set(law["features"]) and m["denominator"]==law["denominator"]}
            dense,lam=dense_baseline(tx,ty,vx,vy,xx);score=metric(yy,dense);row["arms"]["ridge"]={"lambda":lam,"test":score,"relative_test_rmse":score["rmse"]/scale}
            results.append(row);print("SYNTH",case,condition,[(k,round(v["relative_test_rmse"],4) if v["relative_test_rmse"] is not None else None,v.get("structure_exact")) for k,v in row["arms"].items()],flush=True)
    return results

def controls():
    rng=np.random.default_rng(261242);res=[]
    for k in range(6):
        x=rng.uniform(.15,4.,(120,2));y=np.sin((3+k)*x[:,0]*x[:,1])
        m,r=fit_search(x[:70],y[:70],x[70:100],y[70:100],robust=True)
        res.append({"case":k,"admitted":r.get("admitted",False),"test":metric(y[100:],predict(m,x[100:]))})
    m,r=fit_search(np.ones((4,2)),np.arange(4),np.ones((3,2)),np.arange(3))
    return {"outside_family":res,"undersampled_abstained":m is None}

def nist(root):
    out={}
    for name in ("Misra1a","Chwirut1"):
        path=root/(name+".csv");v=np.loadtxt(path,delimiter=",",skiprows=1);x=v[:,0:1];y=v[:,1]
        rng=np.random.default_rng(261243);groups=np.unique(x[:,0]);rng.shuffle(groups)
        n=len(groups);train=groups[:int(.6*n)];val=groups[int(.6*n):int(.8*n)];test=groups[int(.8*n):]
        a=np.isin(x[:,0],train);b=np.isin(x[:,0],val);c=np.isin(x[:,0],test)
        scale=float(np.max(x[a]));xx=x/scale
        row={"source":f"https://itl.nist.gov/div898/strd/nls/data/{name.lower()}.shtml","csv_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"x_scale":scale,"train":int(a.sum()),"validation":int(b.sum()),"test":int(c.sum()),"train_x":sorted(train.tolist()),"validation_x":sorted(val.tolist()),"test_x":sorted(test.tolist()),"arms":{}}
        for robust in (True,False):
            m,r=fit_search(xx[a],y[a],xx[b],y[b],real=True,robust=robust)
            row["arms"]["robust" if robust else "ols"]={"model":m,"selection":r,"test":metric(y[c],predict(m,xx[c]))}
        dense,l=dense_baseline(xx[a],y[a],xx[b],y[b],xx[c],real=True)
        row["arms"]["ridge"]={"lambda":l,"test":metric(y[c],dense)}
        out[name]=row;print("NIST",name,row["arms"],flush=True)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--data",type=Path,default=Path("benchmarks/data/stem-nist"));a=p.parse_args()
    result={"scope":"Generated sparse combinations of elementary functions and rational denominators; train-only enumeration, OLS and robust shortlist refit, validation model selection, independent test. Synthetic noisy incomplete observations and real public NIST measured data. Classical numerical symbolic regression, not pure quantum learning or new physical law certification."}
    result["synthetic"]=randomized_panels();a.out.write_text(json.dumps(result,indent=2)+"\n")
    result["controls"]=controls();result["nist"]=nist(a.data);a.out.write_text(json.dumps(result,indent=2)+"\n")
