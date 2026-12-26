"""Fresh contamination stress and real-data published-family comparator."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import stem_scientific_discovery as s

def run(root,original):
    rng=np.random.default_rng(261245);rows=[]
    # Fresh coefficients and independently drawn data; same support family as pilot.
    for i,base in enumerate(s.hidden_laws()):
        law=dict(base);coeff=rng.choice([-4.,-3.,-2.,1.,2.,4.],len(law["support"])).tolist()
        law["params"]=coeff+([] if law["den"] is None else [float(rng.choice([.15,.25,.4]))])
        x=rng.uniform(.15,4.,(160,2));y=s.predict(law,x)
        tx0=x[:90];ty0=y[:90];vx=x[90:120];vy0=y[90:120];xx=x[120:];yy=y[120:]
        scale=max(np.std(ty0),1e-8);idx=np.sort(rng.choice(90,60,replace=False));tx=tx0[idx]
        ty=ty0[idx]+rng.normal(0,.015*scale,60);vy=vy0+rng.normal(0,.015*scale,30)
        idx=rng.choice(60,9,replace=False);ty[idx]+=rng.choice([-1,1],9)*.6*scale
        idx=rng.choice(30,4,replace=False);vy[idx]+=rng.choice([-1,1],4)*.6*scale
        row={"case":i,"hidden_features":law["features"],"hidden_denominator":law["denominator"],"hidden_params":law["params"],"arms":{}}
        for name,robust,trim in (("soft_l1",True,False),("trim_cauchy",True,True),("ols",False,False)):
            m,r=s.fit_search(tx,ty,vx,vy,robust=robust,trim=trim)
            metric=s.metric(yy,s.predict(m,xx));row["arms"][name]={"model":m,"selection":r,"test":metric,"relative_test_rmse":None if metric["rmse"] is None else metric["rmse"]/scale,"structure_exact":m is not None and set(m["features"])==set(law["features"]) and m["denominator"]==law["denominator"]}
        rows.append(row);print("FRESH",i,[(k,v["relative_test_rmse"],v["structure_exact"]) for k,v in row["arms"].items()],flush=True)
    real={}
    for name,r in original["nist"].items():
        v=np.loadtxt(root/(name+".csv"),delimiter=",",skiprows=1);x=v[:,0:1];y=v[:,1]
        a=np.isin(x[:,0],r["train_x"]);b=np.isin(x[:,0],r["validation_x"]);c=np.isin(x[:,0],r["test_x"]);xx=x/r["x_scale"]
        if name=="Misra1a":
            f=lambda p,z:p[0]*(-np.expm1(-p[1]*z[:,0]));start=[2*max(y[a]),.5]
        else:
            f=lambda p,z:np.exp(-p[0]*z[:,0])/(p[1]+p[2]*z[:,0]);start=[1.,.01,.05]
        q=least_squares(lambda p:f(p,xx[a])-y[a],start,bounds=(1e-8,np.inf)).x
        m,audit=s.fit_search(xx[a],y[a],xx[b],y[b],real=True,robust=True,trim=True)
        real[name]={"published_family_train_fit":{"params_scaled_x":q.tolist(),"validation":s.metric(y[b],f(q,xx[b])),"test":s.metric(y[c],f(q,xx[c]))},"trim_cauchy":{"model":m,"selection":audit,"test":s.metric(y[c],s.predict(m,xx[c]))}}
    return {"scope":"Fresh synthetic coefficients and measurements, same library support families; 15% train contamination and missing observations. Training-only 85% trimmed candidate screen then Cauchy robust refit. Validation competitor score difference <=.01 marks structural ambiguity (heuristic, not confidence interval). NIST published-family comparator fit on training observations only; known law text never enters generated search.","fresh":rows,"real":real}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--data",type=Path,default=Path("benchmarks/data/stem-nist"));a=p.parse_args()
    a.out.write_text(json.dumps(run(a.data,json.loads(a.receipt.read_text())),indent=2)+"\n")
