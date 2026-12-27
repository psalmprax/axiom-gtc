from axiom_gtc.omega_qdc_lower import lower_anf,lower_quadratic
def test_shared_target_and_scratch_counts():
    p=[(7,),(7,),(7,)]
    a=lower_anf(3,p,shared=False);b=lower_anf(3,p)
    assert a['scratch']==b['scratch']==1
    assert sum(g[0]=='CCX' for g in a['gates'])==9
    assert sum(g[0]=='CCX' for g in b['gates'])==3
    q=lower_quadratic(4,[(5,9,6,10)],joint=False)
    assert q['scratch']==0 and sum(g[0]=='CCX' for g in q['gates'])==1

def test_borrowed_bit_commutator_no_clean_scratch():
    from axiom_gtc.omega_qdc_lower import lower_dirty_anf
    r=lower_dirty_anf(3,[(7,),(7,)])
    assert r['width']==5 and r['scratch']==0 and sum(g[0]=='CCX' for g in r['gates'])==4
