"""Target remaining positive-CX ties with open noncommuting symplectic frames.
Original readout settings and native basis preserved. R30 incumbent retained.
"""
import argparse,gzip,json,re,time,collections
from pathlib import Path
from axiom_gtc.open_symplectic_frames import open_frame_compile
from axiom_gtc.segmented_observable_compiler import segmented_slice
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from benchmark_joint_observable_r22 import Case,family,targets
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_observable_rating_r30 import evaluate
from benchmark_segmented_affine_r23 import outcome
ROOT=Path(__file__).resolve().parents[1]

def candidate(case,g,cut,mode,width,beam):
    p=segmented_slice(case.n,case.primitive,[case.obs[i] for i in g],cut);rows=p['program'];j=len(rows)
    while j and rows[j-1][0]=='R':j-=1
    if j==len(rows):return None
    a=open_frame_compile(case.n,[((x,z),v) for _,x,z,v in rows[j:]],p['readouts'],mode=mode,beam_width=beam,max_block=width,work_cap=12000)
    if not a['admitted']:return None
    chart=commuting_readout(case.n,a['readouts']);program=rows[:j]+a['program']+tuple(chart.gates);return program,chart,a

def one(o,r,idx,*,all_groups=False):
    case=Case(family(o['family'],o['input_wires'],o['seed']),tuple(tuple(v) for v in o['observables']),o['seed'],line=o['line']);groups={}
    for i,s in enumerate(r['single']):
        if all_groups or (s['cx']['outcome']=='tie' and s['cx']['chosen']['cx']>0):groups[(i,)]=[s['cx']['chosen']['route'],s['depth']['chosen']['route']]
    if all_groups:
        for p in r['joint'].values():
            for g,k in zip(p['exact_R30']['groups'],p['exact_R30']['routes']):groups.setdefault(tuple(g),[]).append(k)
    added=[];refused=[];attempts=0
    for g,names in sorted(groups.items()):
        cuts={0};
        for name in names:
            for cut in re.findall(r'(?:segment|rolling)_(\d+)',name):cuts.add(int(cut))
        cuts={c for c in cuts if 0<=c<len(case.primitive)}
        # One bounded extension around the incumbent cut, no outcome-based search.
        if not all_groups:cuts.update(max(0,c-8) for c in list(cuts));cuts.update(min(len(case.primitive)-1,c+8) for c in list(cuts))
        seen=set()
        for cut in sorted(cuts):
            for mode,width,beam in (('cx',8,2),('depth',12,2)) if all_groups else (('cx',8,3),('cx',16,3),('depth',12,2)):
                if case.n>24 and (cut!=min(cuts) or mode!='cx'):continue
                attempts+=1;t=time.perf_counter();v=candidate(case,g,cut,mode, min(width,8) if case.n>24 else width,1 if case.n>24 else beam)
                if v is None or v[0] in seen:continue
                p,chart,a=v;seen.add(p);key=f'r31_open_{cut}_{mode}_{width}_{beam}';c=native_circuit(case.n,p,'star_high');receipt=evaluate(case,g,key,c,chart,trim=True)
                if 'refused' in receipt:refused.append(receipt);continue
                receipt['synthesis_seconds']=time.perf_counter()-t;receipt['expanded']=a['expanded'];receipt['open_commuting_blocks']=sum(x['kind']=='open_commuting' for x in a['receipts']);receipt['noncommuting_blocks']=sum(x['kind']=='general_span' for x in a['receipts']);added.append(receipt)
    out=[]
    for i,s0 in enumerate(r['single']):
        row={}
        for m in ('cx','depth'):
            old=s0[m]['chosen'];choice=min([old,*[v for v in added if v['group']==[i]]],key=lambda v:plan_score(v,m));row[m]={'chosen':choice,'base':s0[m]['base'],'strengthened_base':s0[m]['strengthened_base'],'outcome':outcome(choice,s0[m]['base'],m),'vs_R30':outcome(choice,old,m),'vs_strong':outcome(choice,s0[m]['strengthened_base'],m)}
        out.append(row)
    return {'case_index':idx,'family':o['family'],'single':out,'added':added,'refused':refused,'attempts':attempts,'target_groups':list(groups)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int,default=24);p.add_argument('--all-groups',action='store_true');a=p.parse_args();rows=[]
    f=json.load(gzip.open(ROOT/'benchmarks/joint_observable_r22/validation.json.gz','rt'))['cases'];r=json.load(gzip.open(ROOT/'benchmarks/intrinsic_phase_rank_r30/observable-rating.json.gz','rt'))['cases']
    for i in range(a.start,min(len(f),a.start+a.limit)):
        t=time.perf_counter();v=one(f[i],r[i],i,all_groups=a.all_groups);rows.append(v);a.out.write_text(json.dumps({'cases':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,v['family'],len(v['added']),collections.Counter(s['cx']['vs_R30'] for s in v['single']),collections.Counter(s['cx']['outcome'] for s in v['single']),round(time.perf_counter()-t,2),flush=True)
