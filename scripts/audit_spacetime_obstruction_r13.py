"""Finite two-stage collision audit after an additional CLEAN syndrome cycle.

Enumerate a predeclared selection of base-history/clean-first-probe groups
and all final-confirmation single-fault mechanisms on the actual R12 branch.
Separates strict coset ambiguity from logical ambiguity even after one
additional perfect-of-faults physical measurement cycle.
"""
from pathlib import Path
from collections import defaultdict,Counter
from random import Random
import json,sys
from axiom_gtc.confirmed_information_qec import rank_exchange_confirmed_circuit
from axiom_gtc.streamed_information_qec import aggregate_mechanisms,quotient
from axiom_gtc.information_css_schedule import event_signatures

def main(root):
    m=rank_exchange_confirmed_circuit(20,policy='adaptive');mask=(1<<52)-1
    es=event_signatures(m.base);by=defaultdict(list)
    for e in es:
        a=m.actions.get(e.history,'none')
        if a!='none':
            q=m.probes[a].observe(e.joint);by[e.history,q].append(e)
    # Development structural selection: eight largest branch groups and
    # eight fixed-seed random groups, plus the old collision witness group.
    ordered=sorted(by,key=lambda k:(-len(by[k]),k));chosen=list(ordered[:8])
    rng=Random(187284);chosen.extend(rng.sample(ordered[8:],8))
    old=(2199023255552,0)
    if old not in chosen and old in by:chosen.append(old)
    final_cache={};rows=[];witness=None
    for h,q in chosen:
        a=m.actions[h];b=m.decoder.confirmation(h,q)
        if b=='none':rows.append({'h':h,'q':q,'action':a,'confirmation':b,'skipped':'no actual confirmation selected'});continue
        pr=m.confirmations[b]
        if b not in final_cache:
            fs=event_signatures(pr.schedule);groups=aggregate_mechanisms(fs)
            final_cache[b]=[v for vals in groups.values() for v in vals],groups
        fs,fg=final_cache[b]
        # Aggregate same base quotient; all mechanisms share h and q.
        base_classes=defaultdict(list)
        for e in by[h,q]:base_classes[e.joint].append(e)
        if len(base_classes)*sum(len(v) for v in fg.values())>2_000_000:
            rows.append({'h':h,'q':q,'action':a,'confirmation':b,'skipped':'explicit product cap'});continue
        pairs=0;observed=defaultdict(set);after_clean=defaultdict(set);first={};ambiguous=None
        for j,elist in base_classes.items():
            f0=pr.observe(j)
            for fh,bs in fg.items():
                r=f0^fh
                for f in bs:
                    v=j^f.joint;key=r,v&mask;pairs+=len(elist)*f.count
                    observed[r].add(v);after_clean[key].add(v>>52)
                    if key not in first:first[key]=(elist[0],f.representatives[0],v)
                    elif first[key][2]!=v and ambiguous is None:ambiguous=(first[key],(elist[0],f.representatives[0],v))
        row={'h':h,'q':q,'action':a,'confirmation':b,'base_mechanisms':len(by[h,q]),'base_classes':len(base_classes),
             'physical_pairs':pairs,'observed_groups':len(observed),'strict_ambiguous_groups':sum(len(v)>1 for v in observed.values()),
             'terminal_refined_groups':len(after_clean),'logical_ambiguous_groups':sum(len(v)>1 for v in after_clean.values())}
        if ambiguous and witness is None:
            results=[]
            for e,f,v in ambiguous:
                o=m.execute(base_faults={e.location:e.pauli},potential_confirmation_faults={b:{f.location:f.pauli}})
                x=o.x^o.correction_x;z=o.z^o.correction_z
                next_cycle=m.execute(x,z)
                results.append({'base_location':e.location,'base_pauli':e.pauli,'confirmation_location':f.location,
                    'confirmation_pauli':f.pauli,'observations':[o.history,o.probe_history,o.confirmation_history],
                    'terminal_syndrome':list(m.code.syndrome(o.x,o.z)),'logical_coset':list(m.code.logical_masks(o.x,o.z)),
                    'next_clean_observations':[next_cycle.history,next_cycle.probe_history,next_cycle.confirmation_history],
                    'next_clean_residual':[next_cycle.x^next_cycle.correction_x,next_cycle.z^next_cycle.correction_z]})
            assert results[0]['observations']==results[1]['observations']
            assert results[0]['terminal_syndrome']==results[1]['terminal_syndrome'] and results[0]['logical_coset']!=results[1]['logical_coset']
            assert results[0]['next_clean_observations']==results[1]['next_clean_observations']
            witness={'action':a,'confirmation':b,'cases':results}
        rows.append(row);print(row,flush=True)
    Path(root,'spacetime-obstruction.json').write_text(json.dumps({'schema':'axiom.r13.spacetime-obstruction/v1',
        'selection':'8 largest groups, 8 seed-187284 random groups, old witness if distinct; product cap 2m per group',
        'rows':rows,'logical_collision_witness':witness},indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
