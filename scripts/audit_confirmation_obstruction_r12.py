"""Enumerate exact final confirmation observation collisions.

For fixed prior base event and clean first probe, final-stage histories
differ only by final fault signatures. A pair of different physical
mechanisms with the same observation and terminal syndrome but different
logical class cannot both be restored by any observed-only decoder.
"""
from pathlib import Path
from collections import defaultdict,Counter
import json,sys
from axiom_gtc.confirmed_information_qec import *
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.information_css_schedule import event_signatures

def main(root):
    out={}
    for flag in (False,True):
        m=rank_exchange_confirmed_circuit(20,policy='always',flag_confirmation=flag)
        cr=m.confirmations['ZX'];events=event_signatures(cr.schedule);groups=defaultdict(set);logical_groups=defaultdict(set);first={};first_history={};witness=None;strict_witness=None
        mask=(1<<52)-1
        for e in events:
            groups[e.history].add(e.joint);key=e.history,e.joint&mask
            logical_groups[key].add(e.joint>>52)
            old=first.get(key)
            if old is not None and old.joint!=e.joint and witness is None:witness=(old,e)
            first.setdefault(key,e)
            oldh=first_history.get(e.history)
            if oldh is not None and oldh.joint!=e.joint and strict_witness is None:strict_witness=(oldh,e)
            first_history.setdefault(e.history,e)
        row={'events':len(events),'distinct_histories':len(groups),'ambiguous_history_count':sum(len(v)>1 for v in groups.values()),
             'history_and_terminal_pairs':len(logical_groups),'logical_ambiguity_count':sum(len(v)>1 for v in logical_groups.values()),
             'ticks':len(cr.schedule.ticks),'counts':cr.schedule.counts}
        for label,pair in [('logical_collision_witness',witness),('strict_collision_witness',strict_witness)]:
            if not pair:continue
            base=next(e for e in event_signatures(m.base) if m.actions.get(e.history,'none')!='none')
            rows=[]
            for e in pair:
                r=m.execute(base_faults={base.location:base.pauli},potential_confirmation_faults={'ZX':{e.location:e.pauli}})
                a,b=m.code.syndrome(r.x,r.z);u,v=m.code.logical_masks(r.x,r.z)
                rows.append({'fault_location':e.location,'pauli':e.pauli,'location_kind':e.kind,'wires':cr.schedule.locations[e.location].wires,
                             'history':[r.history,r.probe_history,r.confirmation_history],'terminal':[a,b],'logical':[u,v],
                             'residual':[r.x,r.z]})
            assert rows[0]['history']==rows[1]['history']
            assert (rows[0]['terminal'],rows[0]['logical'])!=(rows[1]['terminal'],rows[1]['logical'])
            if label=='logical_collision_witness':assert rows[0]['terminal']==rows[1]['terminal']
            row[label]={'base_location':base.location,'base_pauli':base.pauli,'events':rows}
        out['flagged' if flag else 'plain']=row
        print(flag,row,flush=True)
    Path(root,'confirmation-obstruction.json').write_text(json.dumps({'schema':'axiom.r12.confirmation-obstruction/v1','results':out,
        'semantics':'all single final-stage extraction fault mechanisms; exact observed history and terminal/logical quotient collision census. Prior fixed base mechanism; clean first probe; no decoder terminal oracle'},indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
