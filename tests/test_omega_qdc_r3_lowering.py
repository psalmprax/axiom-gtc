from axiom_gtc.omega_qdc_scalable import decode,lower,zx_local,virtual_measurement

def test_exact_proposal_lowering():
    g=[('CX',0,1),('T',1),('CX',1,2),('S',2),('CX',0,1)];r,o,t,k=decode(3,g)
    assert lower(3,r,o,t,k)
    assert zx_local([('H',0),('H',1),('CX',0,1),('H',0),('H',1)])==(('CX',1,0),)
    assert virtual_measurement(2,3,[('CCX',0,1,2),('HMR',2,9),('IF',9,'CZ',0,1)])==(2,(('RANDOM',9),))
