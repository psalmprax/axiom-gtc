"""Independent BP+OSD memory benchmark with noisy destructive readout.

All compared designs use the same physical Pauli/readout model, same number
of extraction rounds, same BP+OSD configuration and both memory bases.
No final ideal syndrome is used; final checks and logical readout error
come from the simulated destructive physical data readout in each basis.
The event-column model uses independent approximate marginals; the
trajectory sampler instead samples mutually exclusive Pauli outcomes.
"""
import argparse,json,math,time,resource
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import numpy as np
from scipy.sparse import csc_matrix
from ldpc import BpOsdDecoder
from axiom_gtc.external_bicycle_qec import bb_reference,bb_native_extraction,translation_parallel_extraction
from axiom_gtc.sparse_geometry_qec import R16_RECIPES,bicycle_code,redundant_base
from axiom_gtc.selective_cat_spacetime_qec import temporal_base,fast_groups
from axiom_gtc.information_css_schedule import event_signatures,domain_size
from axiom_gtc.streamed_information_qec import project,quotient
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from compare_streamed_qec_r11 import Sampler

def setup(arm):
    if arm.startswith('bb'):
        n=144 if arm.startswith('bb144') else 72
        if arm.endswith('native'):s,r,_=bb_native_extraction(n);return s,r
        c,_,_=bb_reference(n);s=temporal_base(c,fast_groups(c,'ZX'),20,(3,9))
    elif arm.startswith('parallel-'):
        _,rec,w,mode=arm.split('-');s,r,_=translation_parallel_extraction(rec,ancillas=int(w),redundant=mode=='full');return s,r
    elif arm=='r15':
        c=rank_exchange_css64();s=temporal_base(c,fast_groups(c,'ZX'),20,(7,16))
    else:
        rec='redundant' if arm=='risk_redundant' else arm;v=R16_RECIPES[rec]
        c=bicycle_code(*v['group'],v['a'],v['b'])
        if rec=='redundant':return redundant_base(c,v['extras'],seeds=v['seeds'],axes=v['axes'])
        s=temporal_base(c,fast_groups(c,v['axes']),20,v['seeds'])
    return s,lambda j:j&((1<<(len(c.sx)+len(c.sz)))-1)

def axis_view(s,response,axis):
    """Observe only commuting final data readout checks for that memory basis."""
    c=s.code;positions=[]
    for i,op in enumerate(s._ops):
        if op.kind=='readout':
            q=1<<op.wires[0];x,z=s._pullback(q if op.basis=='X' else 0,q if op.basis=='Z' else 0,i)
            if (axis=='X' and z and not x) or (axis=='Z' and x and not z):positions.append(op.obs)
    positions=tuple(sorted(positions));mm=(1<<c.k)-1
    shift=len(c.sx)+len(c.sz)+(c.k if axis=='Z' else 0)
    return positions,lambda j:(j>>shift)&mm,lambda j:project(response(j),positions)

def pairs(s,response,axis,rounds,p,events):
    c=s.code;pos,logical,syn=axis_view(s,response,axis);w=len(pos)
    # First combine categorical alternatives within each physical location,
    # then exact XOR Bernoulli marginal composition across distinct locations.
    loc=defaultdict(Counter)
    for e in events:
        h=project(e.history,pos);j=e.joint;g=syn(j)^h;v=logical(j)
        if h or g or v:loc[e.location,e.kind][(h,g,v)]+=1
    parity={}
    for (_,kind),cts in loc.items():
        for key,mult in cts.items():
            parity[key]=parity.get(key,1.)*(1-2*p[kind]*mult/domain_size(kind))
    # Detector columns for one fault, at each round. The subsequent
    # differential detector sees the syndrome change not the prior readout.
    cols=[];probs=[]
    for (h,g,v),f in sorted(parity.items()):
        rate=(1-f)/2
        if not rate:continue
        for t in range(rounds):
            d=(h<<(w*t))|(g<<(w*(t+1)));cols.append((d,v));probs.append(rate)
    read_rate=p['readout']
    for q in range(c.n):
        j=quotient(c,1<<q,0) if axis=='X' else quotient(c,0,1<<q)
        cols.append((syn(j)<<(w*rounds),logical(j)));probs.append(read_rate)
    # Unobservable events are not given to the decoder; any actual
    # logical flips from them remain in the truth samples.
    agg={}
    for (d,v),rate in zip(cols,probs):
        if d:agg[d,v]=agg.get((d,v),1.)*(1-2*rate)
    keys=sorted(agg);probs=[(1-agg[key])/2 for key in keys]
    indexes=[];ptr=[0]
    for d,_ in keys:
        indexes.extend(q for q in range((rounds+1)*w) if d>>q&1);ptr.append(len(indexes))
    H=csc_matrix((np.ones(len(indexes),np.uint8),np.array(indexes,np.int32),np.array(ptr,np.int32)),shape=((rounds+1)*w,len(keys)))
    return pos,logical,syn,H,np.asarray([v for _,v in keys],np.uint16),probs

def profile(p):return {'cnot':p,'prep':p,'readout':p,'idle':p,'correlated_idle':0.}

def run(arm,rounds,n,rate,output,seed):
    s,response=setup(arm);c=s.code;events=event_signatures(s);sample=Sampler(s,events);p=profile(rate);axes=('X','Z')
    if not 0<rate<.5:raise ValueError('noise rate')
    t=time.monotonic();views={}
    for a in axes:
        pos,logical,syn,H,L,pr=pairs(s,response,a,rounds,p,events)
        decoder=BpOsdDecoder(H,error_channel=pr,max_iter=40,bp_method='minimum_sum',schedule='serial',osd_method='OSD_CS',osd_order=5)
        views[a]=(pos,logical,syn,H,L,decoder)
    setup_seconds=time.monotonic()-t
    master=Random(seed);cnt={a:Counter() for a in axes};dec_time={a:0. for a in axes};draw_time=0.
    for i in range(n):
        rng=Random(master.getrandbits(64));x=z=0;ys=[];ts=time.monotonic()
        for cy in range(rounds):
            h,dx,dz,ff=sample.draw(rng,p,i<16)
            y=h^response(quotient(c,x,z))
            if i<16:
                r=s.execute(x,z,ff);assert(r.history,r.x,r.z)==(y,x^dx,z^dz)
            x^=dx;z^=dz;ys.append(y)
        draw_time+=time.monotonic()-ts
        for a in axes:
            pos,logical,syn,H,L,decoder=views[a];w=len(pos);d=previous=0
            for t,y in enumerate(ys):
                v=project(y,pos);d|=(v^previous)<<(w*t);previous=v
            # Terminal destructive readout. In the Z-basis experiment
            # x errors flip measured bits; X-basis is the dual experiment.
            err=0
            for q in range(c.n):
                if rng.random()<rate:err|=1<<q
            j=quotient(c,x^err,z) if a=='X' else quotient(c,x,z^err)
            truth=logical(j);d|=(syn(j)^previous)<<(w*rounds)
            start=time.monotonic()
            if d:
                sy=np.fromiter((d>>q&1 for q in range(H.shape[0])),dtype=np.uint8,count=H.shape[0])
                v=decoder.decode(sy)
                if not np.array_equal((H@v)&1,sy):cnt[a]['syndrome_mismatch']+=1
                predicted=int(np.bitwise_xor.reduce(L[np.asarray(v,dtype=bool)],initial=np.uint16(0)))
            else:predicted=0
            dec_time[a]+=time.monotonic()-start
            err=truth^predicted;cnt[a]['block_failures']+=bool(err);cnt[a]['logical_bit_failures']+=err.bit_count()
            cnt[a]['nonzero_detector_shots']+=bool(d)
        if (i+1)%100==0:print(arm,rate,rounds,i+1,{a:dict(v) for a,v in cnt.items()},flush=True)
    out={'schema':'axiom.r17.bposd-memory/v1','arm':arm,'rate':rate,'profile':p,'rounds':rounds,'shots_per_basis':n,'seed':seed,
         'resources':{'data':c.n,'k':c.k,'total_wire_budget':s.max_wire,'round_ticks':len(s.ticks),'cnot_per_round':s.counts['cnot'],'final_readout_locations':c.n},
         'detector_shapes':{a:list(views[a][3].shape) for a in axes},'counts':{a:dict(v) for a,v in cnt.items()},'setup_seconds':setup_seconds,
         'decode_seconds':dec_time,'draw_seconds':draw_time,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         'direct_full_circuit_replays':min(n,16)*rounds,'decoder':{'implementation':'ldpc 2.4.0','max_iter':40,'osd':'OSD_CS','order':5,'schedule':'serial'}}
    output.write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('arm');a.add_argument('output',type=Path);a.add_argument('--rounds',type=int,default=3);a.add_argument('--shots',type=int,default=1000);a.add_argument('--rate',type=float,default=.002);a.add_argument('--seed',type=int,default=2172612);p=a.parse_args();run(p.arm,p.rounds,p.shots,p.rate,p.output,p.seed)
