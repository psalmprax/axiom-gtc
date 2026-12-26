"""Prospective measurement design for fitted real-data model alternatives."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtri
import stem_scientific_discovery as s

def run(root,original,followup):
    rng=np.random.default_rng(261246);out={}
    for name,row in original["nist"].items():
        v=np.loadtxt(root/(name+".csv"),delimiter=",",skiprows=1)
        x=v[:,0:1];y=v[:,1];train=np.isin(x[:,0],row["train_x"]);tx=x[train]/row["x_scale"];ty=y[train]
        model=followup["real"][name]["trim_cauchy"]["model"]
        ref=np.asarray(followup["real"][name]["published_family_train_fit"]["params_scaled_x"])
        if name=="Misra1a":f=lambda p,z:p[0]*(-np.expm1(-p[1]*z[:,0]))
        else:f=lambda p,z:np.exp(-p[0]*z[:,0])/(p[1]+p[2]*z[:,0])
        grid=np.linspace(float(x.min()),float(x.max()),101)[:,None]/row["x_scale"]
        def predict(p,z):
            m=dict(model);m["params"]=list(p);return s.predict(m,z)
        p0=np.asarray(model["params"]);base=predict(p0,grid);other=f(ref,grid)
        # Training residual scale is an assumption, includes model misspecification.
        sigma=max(float(np.sqrt(np.mean((f(ref,tx)-ty)**2))),1e-10)
        differences=[]
        groups=np.unique(tx[:,0])
        for _ in range(60):
            chosen=rng.choice(groups,len(groups),replace=True)
            indices=np.concatenate([np.flatnonzero(tx[:,0]==g) for g in chosen])
            bx=tx[indices];by=ty[indices]
            def resid(q):
                got=predict(q,bx)
                return np.full(len(by),1e4) if got is None else (got-by)/max(model["scale"],1e-8)
            lo=np.full(len(p0),-np.inf);hi=np.full(len(p0),np.inf)
            if model["rate_idx"] is not None:lo[-1]=.001;hi[-1]=20.
            try:
                p=least_squares(resid,p0,bounds=(lo,hi),loss="cauchy",f_scale=.025,max_nfev=100).x
                q=least_squares(lambda p:f(p,bx)-by,ref,bounds=(1e-8,np.inf),max_nfev=100).x
                u=predict(p,grid);w=f(q,grid)
                if u is not None and np.isfinite(w).all():differences.append(u-w)
            except ValueError:pass
        diff=base-other;absdiff=abs(diff);boot=np.asarray(differences)
        robust=np.quantile(abs(boot),.1,axis=0) if len(boot) else np.zeros(len(grid))
        i=int(np.argmax(absdiff));j=int(np.argmax(robust))
        def item(k):
            d=float(absdiff[k]);return {"x":float(grid[k,0]*row["x_scale"]),"candidate":float(base[k]),"published_family":float(other[k]),"absolute_difference":d,"bootstrap_abs_difference_p10":float(robust[k]),"iid_repeat_count_for_80pct_known_model":None if d==0 else math.ceil((2*sigma*ndtri(.8)/d)**2)}
        out[name]={"training_residual_rms_assumed_sigma":sigma,"bootstrap_success":len(boot),"max_nominal_separation":item(i),"max_bootstrap_p10_abs_separation":item(j),"scope":"Within observed input range only. Assumed IID Gaussian noise and known point predictions; bootstrap by input group is exploratory, not a physical noise calibration, formal confidence interval, or guaranteed power."}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--followup",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--data",type=Path,default=Path("benchmarks/data/stem-nist"));a=p.parse_args()
    a.out.write_text(json.dumps(run(a.data,json.loads(a.receipt.read_text()),json.loads(a.followup.read_text())),indent=2)+"\n")
