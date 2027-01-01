from axiom_gtc.hardware_css_geometry import steane,basis_frontier
def test_steane_exact():
    a=steane()
    assert (a["n"],a["k"],a["dx"],a["dz"])==(7,1,3,3)
    b=basis_frontier(7,a["sx"],a["sz"])
    assert b["combinations"]==28*28
    assert b["frontier"][0]["dx"]==3
