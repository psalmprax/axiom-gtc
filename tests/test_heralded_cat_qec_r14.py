from random import Random
from axiom_gtc.heralded_cat_qec import *
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.multi_css_sector import MultiCSSCode
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.information_css_schedule import event_signatures

def test_verification_masks_cover_every_dangerous_tree_pattern():
    for k in (2,4,8,9,12,13,16,17):
        masks,patterns=verification_masks(k)
        assert all(m.bit_count()%2==0 for m in masks)
        assert patterns==tuple(sorted(x for x in preparation_patterns(k) if min(x.bit_count(),k-x.bit_count())>1))
        assert all(any((m&x).bit_count()&1 for m in masks) for x in patterns)

def test_rejected_batch_has_no_data_interactions_and_actual_retry():
    c=rank_exchange_css64();b=build_batch(c,'X',(0,),17,20)
    assert all(min(o.wires)>=c.n for o in b.rejected._ops if o.kind=='cnot')
    e=next(e for e in event_signatures(b.accepted) if e.history&b.verification_mask)
    r=execute_batch(b,faults={e.location:e.pauli})
    assert r.rejected and (r.x,r.z)==(0,0)
    # A full small protocol with physical abort/retry: no perfect terminal readout.
    m=HeraldedCatExtraction(c,(b,))
    rr=m.execute(potential_faults={0:{e.location:e.pauli}})
    assert rr['retries']==1 and not rr['aborted'] and (rr['x'],rr['z'])==(0,0)
    rr=m.execute(potential_faults={0:{e.location:e.pauli}},potential_retry_faults={0:{e.location:e.pauli}})
    assert rr['aborted'] and rr['retries']==1

def test_single_check_full_cat_ordinary_singletons_contained():
    c=rank_exchange_css64()
    r1={0};r2={0};one=[]
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:
            j=quotient(c,x,z);r1.add(j);one.append((q,j))
    r2.update(r1)
    for i,(q,j) in enumerate(one):
        for t,k in one[i+1:]:
            if q!=t:r2.add(j^k)
    for axis,index in [('Z',0),('X',0)]:
        b=build_batch(c,axis,(index,),17,20)
        es=event_signatures(b.accepted)
        for e in es:
            if e.history&b.verification_mask:
                r=execute_batch(b,faults={e.location:e.pauli});assert r.rejected
                j=quotient(c,r.x,r.z)
            else:j=e.joint
            assert j in (r2 if e.kind=='correlated_idle' else r1)
        for e in Random(123).sample(es,32):
            r=b.accepted.execute(faults={e.location:e.pauli})
            assert(r.history,r.x,r.z)==(e.history,e.x,e.z)

def test_segmented_inputs_and_prep_fault_equivalence():
    c=MultiCSSCode(4,(15,),(15,),(3,5),(5,3))
    for axis in ('X','Z'):
        b=build_batch(c,axis,(0,),4,6)
        for q in range(c.n):
            for x,z in [(1<<q,0),(0,1<<q)]:
                r=execute_batch(b,x,z);assert not r.rejected and (r.x,r.z)==(x,z)
        for op in b.accepted._ops:
            if op.kind=='prep':
                # Single Pauli parallel to the prepared eigenaxis is
                # harmless; Y differs from the harmful flip by phase.
                benign=op.basis;harmful='X' if benign=='Z' else 'Z'
                u=execute_batch(b,faults={op.location:benign})
                v=execute_batch(b,faults={op.location:harmful})
                w=execute_batch(b,faults={op.location:'Y'})
                assert not u.rejected and u.history==0 and quotient(c,u.x,u.z)==0
                assert(v.rejected,v.history,quotient(c,v.x,v.z))==(w.rejected,w.history,quotient(c,w.x,w.z))


def test_observed_only_compiled_recovery_small_actual_cycle():
    from axiom_gtc.multi_css_sector import MultiCSSSector
    c=MultiCSSCode(4,(15,),(15,),(3,5),(5,3));b=make_batches(c,4,6)
    model=HeraldedCatRecovery(HeraldedCatExtraction(c,b,6),compile_heralded_recovery(c,b))
    # A triggered rejection and clean retry are corrected only from observed bits.
    e=next(e for e in event_signatures(b[0].accepted) if e.history&b[0].verification_mask)
    s=MultiCSSSector(c);r,g,f=model.apply_to_sector(s,potential_faults={0:{e.location:e.pauli}})
    assert r['known_history'] and not r['aborted'] and r['retries']==1 and not f
    assert quotient(c,s.x,s.z)==0
