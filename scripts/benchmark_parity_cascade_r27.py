"""Develop the bounded parity refiner and measured-history score on saved and fresh shots."""
import argparse,json,time,collections
from pathlib import Path
import numpy as np
from ldpc import BpOsdDecoder
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.parity_path_refiner import ParityPathRefiner
from axiom_gtc.conditional_parity_likelihood import ExtraParityLikelihood
from benchmark_correlated_detector_r18 import setup_arm,Decoder,matrix
from benchmark_independent_qec import integers
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection

def choose(paths,score,logical):
    if not paths:return 0
    vals=[(score(p),logical(p)) for p in paths];mn=min(v[0] for v in vals);m=collections.defaultdict(float)
    for c,l in vals:m[l]+=np.exp(mn-c)
    return max(m,key=lambda k:(m[k],-k))

class Fast:
    def __init__(self,s,r,axis,rate,rounds=3):
        p={k:rate for k in ("cnot","prep","idle","readout")};p["correlated_idle"]=0.
        self.view=detector_view(s,r,axis,rounds,joint=False);self.joint=detector_view(s,r,axis,rounds,joint=True)
        es=event_signatures(s);_,cols=categorical_columns(s,self.view,p,es)
        self.keys,self.H,self.L,pr=matrix(cols,self.view.width)
        self.refiner=ParityPathRefiner(self.keys,np.log((1-np.asarray(pr))/np.asarray(pr)),replacement_cap=4,cache_size=8192)
        self.extra=ExtraParityLikelihood(s,self.view,self.joint,p,es,self.keys)
        self.decoders=[]
        for bp,scale,schedule,it,order in (("minimum_sum",1.,"serial",30,0),("minimum_sum",.625,"parallel",36,0),("product_sum",1.,"serial",30,0)):
            self.decoders.append(BpOsdDecoder(self.H,error_channel=pr,max_iter=it,bp_method=bp,ms_scaling_factor=scale,schedule=schedule,osd_method="OSD_CS",osd_order=order))
    def candidates(self,d):
        if not d:return [()]
        sy=np.fromiter((d>>q&1 for q in range(self.view.width)),dtype=np.uint8,count=self.view.width)
        paths=set()
        for dec in self.decoders:
            v=np.asarray(dec.decode(sy),dtype=np.uint8)
            if np.array_equal((self.H@v)&1,sy):paths.add(tuple(map(int,np.flatnonzero(v))))
        return sorted(paths,key=lambda p:(self.refiner.score(p),p))
    def decode(self,d,jd):
        R=self.refiner;start=time.perf_counter();seeds=self.candidates(d);tfast=time.perf_counter()-start
        if not seeds:return {},{},False
        base=choose(seeds,R.score,R.logical)
        if not d:return {k:0 for k in ("fast","refined","extra025","extra05","extra1")},{"fast":tfast,"refine":0.,"extra":0.},True
        start=time.perf_counter();out=R.refine(seeds[:2],d,beam=4,iterations=1,slack=2.)
        pool=tuple(set(seeds)|set(out["paths"]));refined=choose(pool,R.score,R.logical);tref=time.perf_counter()-start
        start=time.perf_counter();obs=self.extra.observed(jd);nll={p:self.extra.nll(p,obs) for p in pool}
        vals={"fast":base,"refined":refined}
        for name,w in (("extra025",.25),("extra05",.5),("extra1",1.)):
            vals[name]=choose(pool,lambda p:R.score(p)+w*nll[p],R.logical)
        return vals,{"fast":tfast,"refine":tref,"extra":time.perf_counter()-start},True

def one(arm,axis,rate,count,seed,*,archived=None,baseline=True):
    s,r=setup_arm(arm,0);p={k:rate for k in ("cnot","prep","readout","idle")};p["correlated_idle"]=0.
    if archived:
        a=np.load(archived,allow_pickle=False);num=min(count,len(a["detectors"]))
        d=np.unpackbits(a["detectors"][:num],axis=1,count=int(a["detector_count"]),bitorder="little").astype(bool);truth=np.unpackbits(a["truth"][:num],axis=1,count=int(a["logical_count"]),bitorder="little").astype(bool)
        sd=d[:,a["split_columns"]]
    else:
        j=export_stim_memory(s,axis,3,p);sp=export_stim_memory(s,axis,3,p,joint=False)
        d,truth=j.circuit.compile_detector_sampler(seed=seed).sample(count,separate_observables=True);sd=d[:,split_projection(j,sp)];num=count
    fast=Fast(s,r,axis,rate);ref=Decoder(s,r,axis,3,p,event_signatures(s),"split-fast-portfolio") if baseline else None
    errs=collections.Counter();elapsed=collections.Counter();paired=collections.defaultdict(collections.Counter)
    for ds,jd,truth in zip(integers(sd),integers(d),integers(truth)):
        val,ts,ok=fast.decode(ds,jd);elapsed.update(ts)
        if ref:
            start=time.perf_counter();v,valid,_=ref.decode(ds);elapsed["baseline"]+=time.perf_counter()-start;bf=(not valid or v!=truth);errs["baseline"]+=bf
        else:bf=False
        for k in ("fast","refined","extra025","extra05","extra1"):
            fail=not ok or val[k]!=truth;errs[k]+=fail
            if ref:paired[k]["rescued"]+=bool(bf and not fail);paired[k]["regressed"]+=bool(not bf and fail)
    return {"arm":arm,"axis":axis,"rate":rate,"shots":num,"seed":seed,"archived":bool(archived),"failures":dict(errs),"elapsed_components":dict(elapsed),"paired":{k:dict(v) for k,v in paired.items()},"cache":fast.refiner.options.cache_info()._asdict()}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",default="parallel-shear8-64-full-cross2");p.add_argument("--rate",type=float,default=.005);p.add_argument("--shots",type=int,default=128);p.add_argument("--seed",type=int,default=310301);p.add_argument("--axis",choices=("X","Z"));p.add_argument("--archived",action="store_true");p.add_argument("--no-baseline",action="store_true");a=p.parse_args()
    rows=[]
    for i,axis in enumerate(("X","Z")):
        if a.axis and a.axis!=axis:continue
        archived=Path(__file__).resolve().parents[1]/"docs/evidence/independent-qec-check/samples"/f"{a.arm}-{axis}-{a.rate}-0.0-3-{291901+i}.npz" if a.archived else None
        row=one(a.arm,axis,a.rate,a.shots,a.seed+i,archived=archived,baseline=not a.no_baseline);rows.append(row);print(row,flush=True)
        a.out.write_text(json.dumps({"scope":"development or independent fresh validation, same physical circuit and matched observations","rows":rows},indent=2)+"\n")
