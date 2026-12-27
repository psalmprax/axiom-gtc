from axiom_gtc.omega_qdc_unitary import qft,native,pauli_blocks,simplify

def test_relative_compute_native_resource():
    a,b=qft(3),qft(3,True)
    assert sum(g[0] in ('T','TDG') for g in (a))==21
    assert sum(g[0] in ('T','TDG') for g in (b))==15
    assert len(b)<len(a)

def test_parity_and_phase_fusion():
    assert len(pauli_blocks([('ZZZ',[('ZZZ',1),('IZZ',1)])]))==6
    assert simplify([('H',0),('X',1),('H',0),('T',1),('TDG',1)])==(('X',1),)
