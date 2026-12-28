"""Matched physical trajectories; joint extraction history vs separated BP+OSD."""
import argparse,json,math,time,resource
from pathlib import Path
from collections import Counter
from random import Random
import numpy as np
from scipy.sparse import csc_matrix
from ldpc import BpOsdDecoder
from benchmark_external_qec_bposd_r17 import setup,profile
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.streamed_information_qec import quotient
from compare_streamed_qec_r11 import Sampler
from axiom_gtc.categorical_order_decoder import CategoricalOrderDecoder
from axiom_gtc.categorical_path_score import CategoricalPathScore

def setup_arm(arm,seed=0):
    if '-cross' in arm:
        from axiom_gtc.external_bicycle_qec import translation_parallel_extraction
        catalog=json.loads((Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/cross-order-finalists.json').read_text());v=catalog[arm]
        s,r,_=translation_parallel_extraction(v['recipe'],ancillas=v['width'],redundant=True,seed=seed,direction_order=v['order']);return s,r
    if '-shared' in arm:
        from axiom_gtc.selective_fault_flags import shared_flag_parallel_base
        name,ct=arm.rsplit('-shared',1);s,r=setup_arm(name,seed);s,r,_=shared_flag_parallel_base(s,r,int(ct));return s,r
    if '-flags' in arm:
        from axiom_gtc.selective_fault_flags import flagged_parallel_base
        name,ct=arm.rsplit('-flags',1);s,r=setup_arm(name,seed);s,r,_=flagged_parallel_base(s,r,int(ct));return s,r
    if arm.startswith('parallel-'):
        from axiom_gtc.external_bicycle_qec import translation_parallel_extraction
        _,rec,w,mode=arm.split('-');s,r,_=translation_parallel_extraction(rec,ancillas=int(w),redundant=mode=='full',seed=seed);return s,r
    return setup(arm)

def matrix(cols,width):
    keys=sorted(k for k in cols if k[0] and cols[k]>0)
    indices=[];ptr=[0]
    for d,_ in keys:
        while d:
            q=d&-d;indices.append(q.bit_length()-1);d^=q
        ptr.append(len(indices))
    H=csc_matrix((np.ones(len(indices),np.uint8),np.array(indices,np.int32),np.array(ptr,np.int32)),shape=(width,len(keys)))
    return keys,H,np.asarray([v for _,v in keys],np.uint16),[cols[k] for k in keys]

class Decoder:
    def __init__(self,s,r,axis,rounds,p,events,mode):
        # Opposite-axis extraction history is the sole information change.
        self.view=detector_view(s,r,axis,rounds,joint=mode.startswith('joint'))
        self.loc,cols=categorical_columns(s,self.view,p,events)
        self.keys,self.H,self.L,self.pr=matrix(cols,self.view.width)
        self.cost=np.log((1-np.asarray(self.pr))/np.asarray(self.pr))
        self.mode=mode
        self.exact=None;self.exact_stats=Counter();self._last_paths=None;self.path_score=CategoricalPathScore(self.loc,self.keys) if 'categorical' in mode else None
        if 'exact' in mode or 'deep' in mode:
            self.exact=CategoricalOrderDecoder(self.view.width,s.code.k,self.loc,order=4 if 'deep4' in mode else 5 if 'deep5' in mode else 3,cap=200000 if 'deep' in mode else 4000000)
            self.decoders=[];return
        self.decoders=[]
        settings=[('minimum_sum',1.,'serial',40,5)]
        if mode=='split-fast-portfolio':
            settings+=[('minimum_sum',.625,'parallel',50,2),('product_sum',1.,'serial',50,2),('minimum_sum',.8,'serial',60,2)]
        elif mode.endswith('portfolio'):
            settings+=[('minimum_sum',.625,'parallel',60,8),('product_sum',1.,'serial',60,5),('minimum_sum',.8,'serial',80,8)]
        for bp,scale,schedule,it,order in settings:
            self.decoders.append(BpOsdDecoder(self.H,error_channel=self.pr,max_iter=it,bp_method=bp,ms_scaling_factor=scale,
                                               schedule=schedule,osd_method='OSD_CS',osd_order=order))
    def decode(self,d,fallback=None):
        if self.exact is not None:
            v,conf,paths,checks,status=self.exact.decode(d)
            self.exact_stats['checks']+=checks;self.exact_stats['paths']+=paths;self.exact_stats['status_'+str(status)]+=1
            if status==0 and ('conservative' not in self.mode or conf>=.9):return v,True,paths
            self.exact_stats['fallback']+=1
            if fallback is None:raise ValueError('exact mode requires split fallback')
            return fallback
        if not d:return 0,True,0
        sy=np.fromiter((d>>q&1 for q in range(self.view.width)),dtype=np.uint8,count=self.view.width)
        if self._last_paths is not None and self._last_paths[0]==d:
            distinct=self._last_paths[1]
        else:
            distinct={}
            for dec in self.decoders:
                v=np.asarray(dec.decode(sy),dtype=np.uint8)
                if not np.array_equal((self.H@v)&1,sy):continue
                bits=np.flatnonzero(v);k=tuple(bits);score=float(self.cost[bits].sum())
                logical=int(np.bitwise_xor.reduce(self.L[bits],initial=np.uint16(0)))
                if k not in distinct:distinct[k]=(score,logical)
            self._last_paths=(d,distinct)
        if not distinct:return 0,False,0
        if self.path_score is not None:
            vals={}
            for bits,(score,v) in distinct.items():
                q,valid=self.path_score.score(bits)
                self.exact_stats['path_score_cap']+=not valid
                if math.isfinite(q):vals[bits]=(-q,v)
            if vals:distinct=vals
        best=min(distinct.values())
        if self.mode.endswith('portfolio'):
            mass={}
            for score,v in distinct.values():mass[v]=mass.get(v,0.)+math.exp(best[0]-score)
            return max(mass,key=lambda k:(mass[k],-k)),True,len(distinct)
        return best[1],True,len(distinct)

def run(arm,rate,n,rounds,seed,schedseed,modes,out):
    s,r=setup_arm(arm,schedseed);c=s.code;es=event_signatures(s);p=profile(rate);sample=Sampler(s,es)
    t0=time.monotonic();dec={(axis,mode):Decoder(s,r,axis,rounds,p,es,mode) for axis in ('X','Z') for mode in modes}
    for axis in ('X','Z'):
        if 'joint-exact' in modes and 'joint-exact-conservative' in modes:
            dec[axis,'joint-exact-conservative'].exact.close()
            dec[axis,'joint-exact-conservative'].exact=dec[axis,'joint-exact'].exact
    setup_s=time.monotonic()-t0
    cnt={mode:{axis:Counter() for axis in ('X','Z')} for mode in modes};dt={mode:0. for mode in modes}
    comparisons={mode:Counter() for mode in modes};master=Random(seed);draw=0.
    def save(done):
        data={'schema':'axiom.r18.correlated-memory/v1','arm':arm,'rate':rate,'profiles':p,'rounds':rounds,'shots_per_basis':done,'planned_shots_per_basis':n,
              'seed':seed,'schedule_seed':schedseed,'modes':modes,'counts':{m:{a:dict(v) for a,v in vs.items()} for m,vs in cnt.items()},'paired':{m:dict(v) for m,v in comparisons.items()},
              'resources':{'data':c.n,'k':c.k,'wires':s.max_wire,'cnot':s.counts['cnot'],'ticks':len(s.ticks)},'setup_seconds':setup_s,'decode_seconds':dt,'draw_seconds':draw,
              'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'detector_shapes':{m:{a:list(dec[a,m].H.shape) for a in ('X','Z')} for m in modes},'exact_stats':{m:{a:dict(dec[a,m].exact_stats) for a in ('X','Z')} for m in modes}}
        out.write_text(json.dumps(data,indent=2)+'\n')
    for i in range(n):
        rng=Random(master.getrandbits(64));x=z=0;ys=[];ts=time.monotonic()
        for cy in range(rounds):
            h,dx,dz,ff=sample.draw(rng,p,i<16);y=h^r(quotient(c,x,z))
            if i<16:
                v=s.execute(x,z,ff);assert(v.history,v.x,v.z)==(y,x^dx,z^dz)
            x^=dx;z^=dz;ys.append(y)
        draw+=time.monotonic()-ts
        for axis in ('X','Z'):
            err=0
            for q in range(c.n):
                if rng.random()<rate:err|=1<<q
            j=quotient(c,x^err,z) if axis=='X' else quotient(c,x,z^err)
            flags={};fallback=None
            for mode in modes:
                obj=dec[axis,mode];d,truth=obj.view.observation(ys,j);t=time.monotonic()
                if mode=='split-categorical-portfolio' and 'split-portfolio' in modes:obj._last_paths=dec[axis,'split-portfolio']._last_paths
                pred,valid,paths=obj.decode(d,fallback);dt[mode]+=time.monotonic()-t
                if mode==modes[0]:fallback=(pred,valid,paths)
                e=truth^pred;fail=bool(e) or not valid;v=cnt[mode][axis]
                v['block_failures']+=fail;v['logical_bit_failures']+=e.bit_count();v['syndrome_mismatch']+=not valid;v['distinct_paths']+=paths
                flags[mode]=fail
            for mode in modes[1:]:
                comparisons[mode]['rescued']+=flags[modes[0]] and not flags[mode]
                comparisons[mode]['regressed']+=not flags[modes[0]] and flags[mode]
        if (i+1)%100==0:save(i+1);print(arm,rate,schedseed,i+1,{m:sum(v['block_failures'] for v in x.values()) for m,x in cnt.items()},flush=True)
    save(n)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('arm');a.add_argument('out',type=Path);a.add_argument('--rate',type=float,default=.002);a.add_argument('--shots',type=int,default=200);a.add_argument('--rounds',type=int,default=3);a.add_argument('--seed',type=int,default=181001);a.add_argument('--schedule-seed',type=int,default=0);a.add_argument('--modes',nargs='+',default=['split','split-exact','joint-exact','joint-exact-conservative']);p=a.parse_args();run(p.arm,p.rate,p.shots,p.rounds,p.seed,p.schedule_seed,p.modes,p.out)
