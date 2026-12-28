"""Accuracy/latency development for a bounded adaptive R18 portfolio.

Physical truth is used only for evaluation. All inference decisions consume
available joint/split detector history, independent marginal models, and
candidate-path likelihoods. Compare the exact existing four-arm portfolio
on the same shot array and audit time budgets separately.
"""
import argparse,json,time,collections
from pathlib import Path
import numpy as np
from ldpc import BpOsdDecoder
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.parity_path_refiner import ParityPathRefiner
from axiom_gtc.conditional_parity_likelihood import ExtraParityLikelihood
from benchmark_correlated_detector_r18 import setup_arm,matrix
from benchmark_independent_qec import integers
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection
from benchmark_parity_cascade_r27 import choose

class Portfolio:
    def __init__(self,s,r,axis,rate,rounds=3):
        p={k:rate for k in ("cnot","prep","idle","readout")};p["correlated_idle"]=0.
        self.view=detector_view(s,r,axis,rounds,joint=False);self.joint=detector_view(s,r,axis,rounds,joint=True)
        es=event_signatures(s);_,cols=categorical_columns(s,self.view,p,es)
        self.keys,self.H,self.L,pr=matrix(cols,self.view.width);self.pr=np.asarray(pr)
        self.cost=np.log((1-self.pr)/self.pr)
        self.R=ParityPathRefiner(self.keys,self.cost,replacement_cap=4,cache_size=8192)
        self.extra=ExtraParityLikelihood(s,self.view,self.joint,p,es,self.keys)
        configs=[("minimum_sum",1.,"serial",40,5),("minimum_sum",.625,"parallel",50,2),("product_sum",1.,"serial",50,2),("minimum_sum",.8,"serial",60,2)]
        self.decoders=[BpOsdDecoder(self.H,error_channel=pr,max_iter=it,bp_method=bp,ms_scaling_factor=scale,schedule=schedule,osd_method="OSD_CS",osd_order=order) for bp,scale,schedule,it,order in configs]
        self.extra_decoder=BpOsdDecoder(self.H,error_channel=pr,max_iter=36,bp_method="minimum_sum",ms_scaling_factor=.8,schedule="parallel",osd_method="OSD_CS",osd_order=2)
    def path(self,dec,sy):
        v=np.asarray(dec.decode(sy),dtype=np.uint8)
        return tuple(map(int,np.flatnonzero(v))) if np.array_equal((self.H@v)&1,sy) else None
    def evaluate(self,d,jd):
        names=("baseline","first2","cascade_strict","cascade_path","cascade_logical","cascade3","refined_full","conditional","combined025","combined05","combined1","cascade_conditional","cascade_cond025")
        if not d:return {k:0 for k in names},{k:0. for k in names},dict(skip_strict=True,skip_path=True,skip_logical=True,skip3=True)
        R=self.R;sy=np.fromiter((d>>q&1 for q in range(self.view.width)),dtype=np.uint8,count=self.view.width)
        raw=[];conv=[];elapsed=[]
        for dec in self.decoders:
            t=time.perf_counter();raw.append(self.path(dec,sy));elapsed.append(time.perf_counter()-t);conv.append(bool(dec.converge))
        paths=tuple(set(p for p in raw if p is not None))
        if not paths:return {k:None for k in names},{k:sum(elapsed) for k in names},{}
        base=choose(paths,R.score,R.logical)
        first2=tuple(set(p for p in raw[:2] if p is not None));f=choose(first2,R.score,R.logical) if first2 else base
        samepath=raw[0] is not None and raw[0]==raw[1]
        samelog=all(p is not None for p in raw[:2]) and R.logical(raw[0])==R.logical(raw[1])
        three=all(p is not None for p in raw[:3]) and len({R.logical(p) for p in raw[:3]})==1
        strict=samepath and all(conv[:2])
        skiplog=samelog and (any(conv[:2]) or samepath)
        out={"baseline":base,"first2":f,"cascade_strict":f if strict else base,"cascade_path":f if samepath else base,"cascade_logical":f if skiplog else base,"cascade3":R.logical(raw[0]) if three else base}
        total=sum(elapsed);ts={"baseline":total,"first2":sum(elapsed[:2]),"cascade_strict":sum(elapsed[:2]) if strict else total,"cascade_path":sum(elapsed[:2]) if samepath else total,"cascade_logical":sum(elapsed[:2]) if skiplog else total,"cascade3":sum(elapsed[:3]) if three else total}
        start=time.perf_counter();seedpool=sorted(paths,key=lambda p:(R.score(p),p))[:2];res=R.refine(seedpool,d,beam=4,iterations=1,slack=2.)
        refined=tuple(set(paths)|set(res["paths"]));out["refined_full"]=choose(refined,R.score,R.logical);tref=time.perf_counter()-start;ts["refined_full"]=total+tref
        start=time.perf_counter();obs=self.extra.observed(jd);wcost=self.extra.reweighted_cost(self.cost,obs,.25)
        self.extra_decoder.update_channel_probs(1/(1+np.exp(np.clip(wcost,.25,700.))))
        ep=self.path(self.extra_decoder,sy);candidate=tuple(set(paths)|({ep} if ep is not None else set()))
        out["conditional"]=choose(candidate,R.score,R.logical);tc=time.perf_counter()-start;ts["conditional"]=total+tc
        start=time.perf_counter();pool=tuple(set(refined)|set(candidate));nll={p:self.extra.nll(p,obs) for p in pool}
        for name,w in (("combined025",.25),("combined05",.5),("combined1",1.)):
            out[name]=choose(pool,lambda p:R.score(p)+w*nll[p],R.logical)
        te=time.perf_counter()-start
        for k in ("combined025","combined05","combined1"):ts[k]=total+tref+tc+te
        skip_cond=skiplog and ep is not None and R.logical(ep)==f
        out["cascade_conditional"]=f if skip_cond else out["conditional"]
        ts["cascade_conditional"]=sum(elapsed[:2])+tc if skip_cond else total+tc
        out["cascade_cond025"]=f if skip_cond else out["combined025"]
        ts["cascade_cond025"]=sum(elapsed[:2])+tc if skip_cond else total+tref+tc+te
        return out,ts,dict(skip_strict=strict,skip_path=samepath,skip_logical=skiplog,skip3=three,skip_cond=skip_cond)

def one(arm,axis,rate,count,seed,*,archived=None):
    s,r=setup_arm(arm,0);p={k:rate for k in ("cnot","prep","idle","readout")};p["correlated_idle"]=0.
    if archived:
        a=np.load(archived,allow_pickle=False);num=min(count,len(a["detectors"]))
        d=np.unpackbits(a["detectors"][:num],axis=1,count=int(a["detector_count"]),bitorder="little").astype(bool);truth=np.unpackbits(a["truth"][:num],axis=1,count=int(a["logical_count"]),bitorder="little").astype(bool);sd=d[:,a["split_columns"]]
    else:
        j=export_stim_memory(s,axis,3,p);sp=export_stim_memory(s,axis,3,p,joint=False)
        d,truth=j.circuit.compile_detector_sampler(seed=seed).sample(count,separate_observables=True);sd=d[:,split_projection(j,sp)];num=count
    dec=Portfolio(s,r,axis,rate);errs=collections.Counter();elapsed=collections.Counter();paired=collections.defaultdict(collections.Counter);skips=collections.Counter()
    for ds,jd,truth in zip(integers(sd),integers(d),integers(truth)):
        val,ts,sk=dec.evaluate(ds,jd);elapsed.update(ts);skips.update(sk);bf=val["baseline"]!=truth
        for k,v in val.items():
            fail=v!=truth;errs[k]+=fail
            if k!="baseline":paired[k]["rescued"]+=bool(bf and not fail);paired[k]["regressed"]+=bool(not bf and fail)
    return {"arm":arm,"axis":axis,"rate":rate,"shots":num,"seed":seed,"archived":bool(archived),"failures":dict(errs),"elapsed":dict(elapsed),"skips":dict(skips),"paired":{k:dict(v) for k,v in paired.items()},"cache":dec.R.options.cache_info()._asdict()}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",default="parallel-shear8-64-full-cross2");p.add_argument("--rate",type=float,default=.005);p.add_argument("--shots",type=int,default=128);p.add_argument("--seed",type=int,default=311301);p.add_argument("--axis",choices=("X","Z"));p.add_argument("--archived",action="store_true");a=p.parse_args()
    rows=[]
    for i,axis in enumerate(("X","Z")):
        if a.axis and a.axis!=axis:continue
        archived=Path(__file__).resolve().parents[1]/"docs/evidence/independent-qec-check/samples"/f"{a.arm}-{axis}-{a.rate}-0.0-3-{291901+i}.npz" if a.archived else None
        row=one(a.arm,axis,a.rate,a.shots,a.seed+i,archived=archived);rows.append(row);print(row,flush=True)
        a.out.write_text(json.dumps({"scope":"development or independent fresh validation; same raw samples","rows":rows},indent=2)+"\n")
