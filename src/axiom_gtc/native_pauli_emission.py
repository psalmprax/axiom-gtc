"""Exact native gate spelling for canonical Pauli rotations.

Recognize the controlled-phase identity in a diagonal three-gadget block,
then use direct local and uniform two-wire Pauli rotations. General products
use an explicit signed basis chart and parity tree. Equivalence is up to a
global phase for recovered controlled phases and identity rotations.
"""
from .continuous_heisenberg import PhaseAngle
from .rolling_pauli_frame import rotation_charts,_undo

def _angle(a):return a if isinstance(a,PhaseAngle) else PhaseAngle.radians(a)

def recover_controlled_phases(program):
    """Recognize literal or permuted consecutive triples of commuting Z
    rotations. No approximation or angle threshold; exact rational identity.
    """
    src=tuple(program);out=[];i=0;recovered=0
    while i<len(src):
        block=src[i:i+3]
        if len(block)==3 and all(len(r)==4 and r[0]=="R" and r[1]==0 and type(r[2]) is int and r[2]>0 for r in block):
            singles=[r for r in block if r[2].bit_count()==1]
            pairs=[r for r in block if r[2].bit_count()==2]
            if len(singles)==2 and len(pairs)==1 and singles[0][2]|singles[1][2]==pairs[0][2] and singles[0][2]!=singles[1][2]:
                a,b,c=(_angle(r[3]) for r in (*singles,pairs[0]))
                try:matched=(a==b and a+c==PhaseAngle());double=a+a if matched else None
                except ValueError:double=None
                if double is not None:
                    out.append(("CP",singles[0][2].bit_length()-1,singles[1][2].bit_length()-1,double))
                    i+=3;recovered+=1;continue
        out.append(src[i]);i+=1
    return tuple(out),recovered

def native_pauli_rows(n,program,*,style="star_high"):
    if type(n) is not int or not 1<=n<=4096 or style not in ("star_high","star_low","tree_high"):raise ValueError("emission style or width")
    program=tuple(program)
    for row in program:
        if not row:raise ValueError("empty gate")
        if row[0]=="R" and (len(row)!=4 or any(type(m) is not int or not 0<=m<1<<n for m in row[1:3])):raise ValueError("Pauli mask")
    out=[];program,_=recover_controlled_phases(program)
    for op,*w in program:
        if op!="R":out.append((op,*w));continue
        x,z,a=w
        if any(type(m) is not int or not 0<=m<1<<n for m in (x,z)):raise ValueError("Pauli mask")
        support=x|z
        if not support:continue
        wires=[j for j in range(n) if support>>j&1]
        if len(wires)==1:
            out.append(("RY" if x and z else "RX" if x else "RZ",wires[0],a));continue
        if len(wires)==2 and (x==z or not x or not z):
            out.append(("RYY" if x and z else "RXX" if x else "RZZ",*wires,a));continue
        root=wires[0] if style=="star_low" else wires[-1]
        opts=[(g,shape) for p,g,shape in rotation_charts(x,z) if p==root]
        if not opts:raise ArithmeticError("missing parity chart")
        chart=next((g for g,shape in opts if shape==("tree" if style=="tree_high" else "star")),opts[0][0])
        out.extend(chart);out.append(("RZ",root,a));out.extend(_undo(chart))
    return tuple(out)
