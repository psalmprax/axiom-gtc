"""Matched high-rate CSS correction and exhaustive syndrome-only decoder replay."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import statistics
import time
import tracemalloc
import numpy as np
from axiom_gtc.highrate_css64 import highrate_css64,ROOT_PARAMETERS
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSDecoder,MultiCSSSector
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder,FIELD_POLYNOMIAL

ROOT=Path(__file__).resolve().parents[1]
SEED=261226

def direct(mask,rows):return sum(((mask&r).bit_count()%2)<<j for j,r in enumerate(rows))

def bits(rng,n,w):return sum(1<<j for j in rng.sample(range(n),w))

def timed(fn):
    start=time.perf_counter();v=fn();return v,time.perf_counter()-start

def setup(factory):
    decoder,seconds=timed(factory)
    tracemalloc.start();copy=factory();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del copy
    return decoder,{'setup_seconds':seconds,'incremental_python_traced_retained_bytes':current,'incremental_python_traced_peak_bytes':peak}

def exhaustive(code,decoder):
    start=time.perf_counter();counts=[]
    for axis,rows,expected_mask in ((decoder.x_axis,code.sz,(1<<64)-1),(decoder.z_axis,code.sx,(1<<63)-1)):
        count=0
        for w in range(4):
            for pos in combinations(range(64),w):
                mask=sum(1<<q for q in pos);syn=direct(mask,rows);rep=axis.decode(syn)
                if rep!=mask&expected_mask:raise AssertionError((axis.spectator,w,mask,rep))
                count+=1
        counts.append(count)
    return {'x_masks':counts[0],'z_masks':counts[1],'total_masks':sum(counts),'all_exact_active_representatives':True,'seconds':time.perf_counter()-start}

def graph_panel(code,state,rng):
    # Actual interim candidate masks, independently copied and hash-pinned from APEDP.
    raw=(ROOT/'benchmarks/data/qec64-parity-one-interim.json').read_bytes();r=json.loads(raw)
    t=sum(1<<j for j in r['sites']);S=1<<63
    candidate=MultiCSSCode(64,*(tuple(map(int,r[k])) for k in ('sx','sz','lx','lz')))
    lift=lambda v:v|(S if (v&t).bit_count()%2 else 0)
    expected=MultiCSSCode(64,code.sx+(S|t,),tuple(lift(v) for v in code.sz if v!=S),code.lx,tuple(lift(v) for v in code.lz))
    assert candidate==expected
    # Generic two-site extension exercises both effective active and lifted spectator.
    geometries=[('actual_interim',candidate,t),('two_site_control',MultiCSSCode(64,code.sx+(S|3,),tuple(v|(S if (v&3).bit_count()%2 else 0) for v in code.sz if v!=S),code.lx,tuple(v|(S if (v&3).bit_count()%2 else 0) for v in code.lz)),3)]
    results=[]
    for name,c,g in geometries:
        pure,pure_setup=timed(lambda:BCHMultiCSSDecoder(c,spectator_x_mask=g));d,hybrid_setup=timed(lambda:BCHMultiCSSDecoder(c,spectator_x_mask=g,hybrid_radius=2));cases=[]
        for w in range(7):
            for i in range(60):
                x=bits(rng,63,w);z=bits(rng,63,i%4)
                physical_x=x^(S|g) if i%2 else x;physical_z=z|S if i%3 else z
                cases.append((physical_x,physical_z,x,physical_z))
        syndromes=[(direct(x,c.sz),direct(z,c.sx)) for x,z,_,_ in cases];benchmark=[]
        for _ in range(3):
            a,t1=timed(lambda:[pure.representative(s) for s in syndromes]);b,t2=timed(lambda:[d.representative(s) for s in syndromes]);assert a==b==[(ex,ez) for _,_,ex,ez in cases];benchmark.append({'pure_seconds':t1,'hybrid2_seconds':t2})
        start=time.perf_counter();count=0
        for x,z,ex,ez in cases:
            syn=(direct(x,c.sz),direct(z,c.sx));rep=d.representative(syn);assert rep==(ex,ez)
            q=MultiCSSSector(c,state).pauli(x,z);q_ref=MultiCSSSector(c,state).pauli(x,z).pauli(*rep).canonicalize()
            assert d.correct(q)==syn;np.testing.assert_array_equal(q.state,q_ref.state);count+=1
        results.append({'name':name,'graph_mask':hex(g),'x_checks':len(c.sx),'z_checks':len(c.sz),'logical_q':c.k,'effective_bound_cases_exact':count,'setup_excluded_crosscheck_seconds':time.perf_counter()-start,'pure_setup_seconds':pure_setup,'hybrid2_setup_seconds':hybrid_setup,'representative_trials':benchmark,'pure_query_median_seconds':statistics.median(v['pure_seconds'] for v in benchmark),'hybrid2_query_median_seconds':statistics.median(v['hybrid2_seconds'] for v in benchmark),'hybrid_entries':[d.x_axis.low_table_entries,d.z_axis.low_table_entries]})
    return {'candidate_receipt_sha256':hashlib.sha256(raw).hexdigest(),'actual_candidate_interval':[r['lower'],r['upper']],'geometries':results,'scope':'For graph extension, guarantee concerns effective active X mask a XOR T if X spectator, active Z mask unchanged; spectator Z recovered by extra graph X check. No guarantee for physical X weight6 when wt(T)>1.'}

def physical_graph_panel(code,state,rng):
    raw=(ROOT/'benchmarks/data/qec64-parity-two-interim.json').read_bytes();r=json.loads(raw);S=1<<63;t=sum(1<<j for j in r['sites']);assert t==3
    c=MultiCSSCode(64,*(tuple(map(int,r[k])) for k in ('sx','sz','lx','lz')))
    lift=lambda v:v|(S if (v&t).bit_count()%2 else 0)
    assert c==MultiCSSCode(64,code.sx+(S|t,),tuple(lift(v) for v in code.sz if v!=S),code.lx,tuple(lift(v) for v in code.lz))
    effective=BCHMultiCSSDecoder(c,spectator_x_mask=t,hybrid_radius=2);physical=BCHMultiCSSDecoder(c,spectator_x_mask=t,hybrid_radius=2,physical_min_weight=True);panel=[];syndromes=[];stats=[]
    for w in range(7):
        counts={'weight':w,'cases':100,'effective_abstentions':0,'effective_residual_logical':0,'physical_abstentions':0,'physical_residual_logical':0}
        for i in range(100):
            if i%2 and w:
                # Force disjoint active positions at weight six: effective mask weight7.
                pool=range(2,63) if w==6 else range(63)
                x=S|sum(1<<j for j in rng.sample(pool,w-1))
            else:x=bits(rng,63,w)
            z=bits(rng,64,i%4);syn=c.syndrome(x,z);e=effective.decode_x(syn[0]);p=physical.decode_x(syn[0]);syndromes.append(syn[0]);panel.append((x,z))
            for name,rep in [('effective',e),('physical',p)]:
                if rep is None:counts[name+'_abstentions']+=1
                else:
                    assert c.syndrome(rep,0)[0]==syn[0]
                    if c.logical_masks(rep^x,0)!=(0,0):counts[name+'_residual_logical']+=1
            assert p is not None and p.bit_count()<=x.bit_count()
            if w<=5:assert c.logical_masks(p^x,0)==(0,0)
            rep=physical.representative(syn);assert rep is not None
            q=MultiCSSSector(c,state).pauli(x,z);ref=MultiCSSSector(c,state).pauli(x,z).pauli(*rep).canonicalize()
            assert physical.correct(q)==syn;np.testing.assert_array_equal(q.state,ref.state)
        stats.append(counts)
    a,b=4276312,9223373137599528960;word=a^b;s=c.syndrome(a,0)[0];assert a.bit_count()==b.bit_count()==6 and word.bit_count()==12 and c.syndrome(b,0)[0]==s and c.logical_masks(word,0)!=(0,0)
    chosen=physical.decode_x(s);assert chosen==min(a,b);residuals=[c.logical_masks(chosen^e,0)[0] for e in (a,b)];assert sum(v!=0 for v in residuals)==1
    # The radius bound is not a failure detector for arbitrary high weights.
    beyond={'cases':160,'abstentions':0,'admitted_verified':0,'admitted_residual_logical':0}
    for w in range(7,11):
        for _ in range(40):
            x=bits(rng,64,w);s=c.syndrome(x,0)[0];rep=physical.decode_x(s)
            if rep is None:beyond['abstentions']+=1
            else:
                assert rep.bit_count()<=6 and c.syndrome(rep,0)[0]==s;beyond['admitted_verified']+=1;beyond['admitted_residual_logical']+=c.logical_masks(rep^x,0)!=(0,0)
    trials=[]
    for i in range(3):
        a,t1=timed(lambda:[effective.decode_x(s) for s in syndromes]);b,t2=timed(lambda:[physical.decode_x(s) for s in syndromes]);trials.append({'effective_seconds':t1,'physical_min_weight_seconds':t2})
    return {'candidate_receipt_sha256':hashlib.sha256(raw).hexdigest(),'graph_mask':hex(t),'root_candidate_interval':[r['lower'],r['upper']],'physical_weight_panel':stats,'weight6_logical_tie':{'errors':[4276312,9223373137599528960],'shared_syndrome':8014637298,'chosen':chosen,'residual_logical_X_masks':residuals,'difference_weight':word.bit_count()},'beyond_radius':beyond,'X_query_trials':trials,'effective_X_median_seconds':statistics.median(v['effective_seconds'] for v in trials),'physical_min_weight_X_median_seconds':statistics.median(v['physical_min_weight_seconds'] for v in trials),'scope':'X two physical spectator hypotheses, deterministic minimum physical weight at radius <=6; actual graph dX>=12 guarantees logical correction for physical weight<=5, not all weight6. This is X only; current Z decoder radius3 does not realize the APEDP combined truncated-MAP bound.'}

def final_graph_panel(code,state,rng):
    raw=(ROOT/'benchmarks/data/qec64-parity-optimized.json').read_bytes();r=json.loads(raw);S=1<<63;t=int(r['selected_mask']);assert t==5123
    c=MultiCSSCode(64,*(tuple(map(int,r[k])) for k in ('sx','sz','lx','lz')))
    lift=lambda v:v|(S if (v&t).bit_count()%2 else 0)
    assert c==MultiCSSCode(64,code.sx+(S|t,),tuple(lift(v) for v in code.sz if v!=S),code.lx,tuple(lift(v) for v in code.lz))
    effective=BCHMultiCSSDecoder(c,spectator_x_mask=t,hybrid_radius=2);physical=BCHMultiCSSDecoder(c,spectator_x_mask=t,hybrid_radius=2,physical_min_weight=True);stats=[];syns=[]
    for w in range(7):
        counts={'weight':w,'cases':100,'effective_abstentions':0,'effective_residual_logical':0,'physical_abstentions':0,'physical_residual_logical':0}
        for i in range(100):
            if i%2 and w:
                pool=[j for j in range(63) if not (t>>j&1)] if w>=4 else range(63)
                x=S|sum(1<<j for j in rng.sample(pool,w-1))
            else:x=bits(rng,63,w)
            z=bits(rng,64,i%4);syn=c.syndrome(x,z);e=effective.decode_x(syn[0]);p=physical.decode_x(syn[0]);syns.append(syn[0])
            for name,rep in [('effective',e),('physical',p)]:
                if rep is None:counts[name+'_abstentions']+=1
                else:
                    assert c.syndrome(rep,0)[0]==syn[0]
                    if c.logical_masks(rep^x,0)!=(0,0):counts[name+'_residual_logical']+=1
            assert p is not None and p.bit_count()<=x.bit_count()
            if w<=5:assert c.logical_masks(p^x,0)==(0,0)
            rep=physical.representative(syn);assert rep is not None
            q=MultiCSSSector(c,state).pauli(x,z);ref=MultiCSSSector(c,state).pauli(x,z).pauli(*rep).canonicalize()
            assert physical.correct(q)==syn;np.testing.assert_array_equal(q.state,ref.state)
        stats.append(counts)
    # Independently found Gray-traversal active X logical word of weight 14 with all T sites.
    active_word=720875165382349831;word=(active_word^t)|S
    assert active_word.bit_count()==14 and (active_word&t)==t and code.syndrome(active_word,0)==(0,0) and code.logical_masks(active_word,0)!=(0,0)
    assert word.bit_count()==11 and c.syndrome(word,0)==(0,0) and c.logical_masks(word,0)!=(0,0)
    a=sum(1<<j for j in [i for i in range(64) if word>>i&1][:5]);b=word^a;s=c.syndrome(a,0)[0];assert a.bit_count()==5 and b.bit_count()==6 and c.syndrome(b,0)[0]==s
    p=physical.decode_x(s);assert p is not None and p.bit_count()<=5
    residuals=[c.logical_masks(p^e,0)[0] for e in (a,b)];assert residuals[0]==0 and residuals[1]!=0
    trials=[]
    for i in range(3):
        _,t1=timed(lambda:[effective.decode_x(s) for s in syns]);_,t2=timed(lambda:[physical.decode_x(s) for s in syns]);trials.append({'effective_seconds':t1,'physical_min_weight_seconds':t2})
    return {'candidate_receipt_sha256':hashlib.sha256(raw).hexdigest(),'graph_mask':hex(t),'root_candidate_interval':[r['failure_lower'],r['failure_upper']],'source_X_logical_weight_10_11_12':r['X_logical_weight_10_11_12'],'physical_weight_panel':stats,'weight5_vs6_logical_ambiguity':{'active_weight14_witness':active_word,'physical_weight11_witness':word,'errors':[a,b],'shared_syndrome':s,'chosen':p,'residual_logical_X_masks':residuals},'X_query_trials':trials,'effective_X_median_seconds':statistics.median(v['effective_seconds'] for v in trials),'physical_min_weight_X_median_seconds':statistics.median(v['physical_min_weight_seconds'] for v in trials),'scope':'Physical minimum-weight X <=6 on actual selected graph mask5123; dX11 guarantees logical correction for physical weight<=5. Weight6 can alias weight5, as concrete weight11 witness shows. Z uses only existing radius3 in this benchmark, not full source MAP bound.'}

def run():
    code=highrate_css64();old,os=setup(lambda:MultiCSSDecoder(code,3,3));new,ns=setup(lambda:BCHMultiCSSDecoder(code));hy1,h1=setup(lambda:BCHMultiCSSDecoder(code,hybrid_radius=1));hy2,h2=setup(lambda:BCHMultiCSSDecoder(code,hybrid_radius=2));rng=random.Random(SEED)
    low=[(bits(rng,64,j%4),bits(rng,64,(j//4)%4)) for j in range(512)]
    syndrome=[(direct(x,code.sz),direct(z,code.sx)) for x,z in low]
    trials=[]
    for j in range(3):
        if j%2:b,t2=timed(lambda:[new.representative(s) for s in syndrome]);a,t1=timed(lambda:[old.representative(s) for s in syndrome])
        else:a,t1=timed(lambda:[old.representative(s) for s in syndrome]);b,t2=timed(lambda:[new.representative(s) for s in syndrome])
        h1v,t3=timed(lambda:[hy1.representative(s) for s in syndrome]);h2v,t4=timed(lambda:[hy2.representative(s) for s in syndrome])
        assert a==b==h1v==h2v==[(x,z&((1<<63)-1)) for x,z in low]
        trials.append({'table_seconds':t1,'BCH_seconds':t2,'hybrid1_seconds':t3,'hybrid2_seconds':t4,'ratio_table_over_BCH':t1/t2})
    dominant=[(bits(rng,64,j%3),bits(rng,64,(j//3)%3)) for j in range(512)];dominant_syn=[(direct(x,code.sz),direct(z,code.sx)) for x,z in dominant];dominant_trials=[]
    for i in range(3):
        a,t1=timed(lambda:[old.representative(s) for s in dominant_syn]);b,t2=timed(lambda:[new.representative(s) for s in dominant_syn]);c,t3=timed(lambda:[hy1.representative(s) for s in dominant_syn]);d,t4=timed(lambda:[hy2.representative(s) for s in dominant_syn]);assert a==b==c==d==[(x,z&((1<<63)-1)) for x,z in dominant];dominant_trials.append({'table_seconds':t1,'BCH_seconds':t2,'hybrid1_seconds':t3,'hybrid2_seconds':t4})
    state=np.random.default_rng(SEED).normal(size=1<<code.k)+1j*np.random.default_rng(SEED+1).normal(size=1<<code.k);state=state/np.linalg.norm(state)
    def complete(decoder,fast):
        q=MultiCSSSector(code,state);out=[]
        for x,z in low:
            q.pauli(x,z);s=decoder.correct(q) if fast else q.correct(decoder);out.append((s,q.state.copy()))
        return out
    complete_trials=[]
    for j in range(3):
        if j%2:b,t2=timed(lambda:complete(new,True));a,t1=timed(lambda:complete(old,False))
        else:a,t1=timed(lambda:complete(old,False));b,t2=timed(lambda:complete(new,True))
        h1v,t3=timed(lambda:complete(hy1,True));h2v,t4=timed(lambda:complete(hy2,True))
        for x,y,z,w in zip(a,b,h1v,h2v):assert x[0]==y[0]==z[0]==w[0] and np.array_equal(x[1],y[1]) and np.array_equal(x[1],z[1]) and np.array_equal(x[1],w[1])
        # Release large copied outputs before next trial.
        del a,b,h1v,h2v
        complete_trials.append({'table_seconds':t1,'BCH_fast_sector_seconds':t2,'hybrid1_seconds':t3,'hybrid2_seconds':t4,'ratio_table_over_BCH':t1/t2})
    high=[]
    for w in range(4,7):
        accepted_old=accepted_new=0
        for j in range(100):
            x=bits(rng,63,w);z=bits(rng,63,j%4)
            if j%2:x|=1<<63
            if j%3==0:z|=1<<63
            syn=(direct(x,code.sz),direct(z,code.sx));a=old.representative(syn);b=new.representative(syn)
            accepted_old+=a is not None;accepted_new+=b is not None
            assert b==hy1.representative(syn)==hy2.representative(syn)==(x,z&((1<<63)-1))
            q=MultiCSSSector(code,state).pauli(x,z);assert new.correct(q)==syn
            expected=state*(-1 if (x&b[1]).bit_count()%2 else 1);np.testing.assert_array_equal(q.state,expected)
        high.append({'active_X_weight':w,'cases':100,'table_admitted':accepted_old,'BCH_admitted_exact':accepted_new})
    controls={'higher_weight_cases':0,'abstentions':0,'verified_admissions':0,'admitted_residual_logical':0,'logical_witnesses':0}
    for w in range(7,11):
        for _ in range(40):
            x=bits(rng,63,w);z=bits(rng,63,4);q=MultiCSSSector(code,state).pauli(x,z);syn=q.syndrome();rep=new.representative(syn);controls['higher_weight_cases']+=1
            if rep is None:
                assert new.correct(q) is None and (q.x,q.z)==(x,z) and np.array_equal(q.state,state);controls['abstentions']+=1
            else:
                assert code.syndrome(*rep)==syn and (rep[0]&((1<<63)-1)).bit_count()<=6 and rep[1].bit_count()<=3
                controls['verified_admissions']+=1;controls['admitted_residual_logical']+=code.logical_masks(x^rep[0],z^rep[1])!=(0,0)
    for x,z in ((code.lx[0],0),(0,code.lz[-1]),(code.lx[0],code.lz[0])):
        q=MultiCSSSector(code,state).pauli(x,z);ref=MultiCSSSector(code,state).pauli(x,z).canonicalize();assert q.syndrome()==(0,0) and new.correct(q)==(0,0);np.testing.assert_array_equal(q.state,ref.state);assert not np.array_equal(q.state,state);controls['logical_witnesses']+=1
    def summary(trials,a,b):return {'trials':trials,'table_median_seconds':statistics.median(v[a] for v in trials),'BCH_median_seconds':statistics.median(v[b] for v in trials),'hybrid1_median_seconds':statistics.median(v['hybrid1_seconds'] for v in trials),'hybrid2_median_seconds':statistics.median(v['hybrid2_seconds'] for v in trials),'ratio_of_medians':statistics.median(v[a] for v in trials)/statistics.median(v[b] for v in trials)}
    files=['src/axiom_gtc/bch_css_decoder.py','src/axiom_gtc/multi_css_sector.py','src/axiom_gtc/highrate_css64.py','benchmarks/bch_css_decoder_benchmark.py','benchmarks/data/qec64-parity-one-interim.json','benchmarks/data/qec64-parity-two-interim.json','benchmarks/data/qec64-parity-optimized.json']
    return {'source_GTC_commit':'8769f2b37d43eea49a7d2056af04ef9237ba98c1','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'seed':SEED,'root_parameters':list(ROOT_PARAMETERS),'field_polynomial':hex(FIELD_POLYNOMIAL),'allocated_q':code.n,'logical_q':code.k,'x_checks':len(code.sx),'z_checks':len(code.sz),'setup':{'table_radius3':os,'BCH_radius6_3':ns,'hybrid1_BCH_radius6_3':h1,'hybrid2_BCH_radius6_3':h2,'hybrid1_entries':[hy1.x_axis.low_table_entries,hy1.z_axis.low_table_entries],'hybrid2_entries':[hy2.x_axis.low_table_entries,hy2.z_axis.low_table_entries],'table_entries':[len(t) for t in old._tables],'BCH_measured_root_linear_masks':sum(len(v) for axis in (new.x_axis,new.z_axis) for v in axis.map_masks)+1,'BCH_packed_map_bytes':(12*6+6*6+1)*8,'shared_GF64_multiplication_table_payload_bytes':4096},'low_weight_cases_per_trial':len(low),'representative_query_only':summary(trials,'table_seconds','BCH_seconds'),'dominant_le2_query_only':summary(dominant_trials,'table_seconds','BCH_seconds'),'complete_sector_correction':summary(complete_trials,'table_seconds','BCH_fast_sector_seconds'),'higher_X_radius_panel':high,'negative_controls':controls,'graph_extension':graph_panel(code,state,rng),'physical_graph_X':physical_graph_panel(code,state,rng),'final_graph_X':final_graph_panel(code,state,rng),'exhaustive_low_weight':exhaustive(code,new),'scope':'Ideal data-error syndrome only; exact full measured-check verification. X active radius 6, Z active radius 3; spectator-X corrected separately, spectator-Z harmless. Warm query timing and full correction measured separately; full correction includes state setup and identical copied logical outputs; decoder setup/traced memory separately. No guarantee outside bounded radius or hardware extraction claim.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
