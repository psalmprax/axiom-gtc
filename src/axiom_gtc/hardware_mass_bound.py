"""Certified integer subdistribution convolution for categorical XOR faults."""
from collections import defaultdict
from fractions import Fraction

def quantize(locations,scale=1<<60):
    if type(scale)is not int or scale<=0:raise ValueError("scale")
    out=[]
    for loc in locations:
        d=defaultdict(Fraction)
        for k,p in loc:
            if type(k)is not int or k<0 or type(p)is not Fraction or not 0<=p<=1:raise ValueError("channel")
            d[k]+=p
        total=sum(d.values(),Fraction())
        if not 0<=total<=1:raise ValueError("categorical simplex")
        d[0]+=1-total
        out.append([(k,int(p*scale)) for k,p in sorted(d.items()) if int(p*scale)>0])
    return out

def lower_mass(locs,decision,cap=2048,scale=1<<60):
    """Keep top-cap exact integer lower state masses after each step.
    Discarded and rounded mass are counted against success; no independence
    beyond the supplied independent physical location model is assumed.
    """
    if type(cap)is not int or cap<1 or type(scale)is not int or scale<1:raise ValueError("budget")
    mass={0:scale};supports=[]
    for loc in locs:
        if any(type(s)is not int or s<0 or type(p)is not int or p<0 for s,p in loc) or sum(p for _,p in loc)>scale:raise ValueError("lower channel")
        nxt=defaultdict(int)
        for k,v in mass.items():
            for s,p in loc:nxt[k^s]+=v*p
        # Floor only after summing all incoming retained paths.
        entries=[(k,v//scale) for k,v in nxt.items() if v>=scale]
        if len(entries)>cap:entries=sorted(entries,key=lambda r:(-r[1],r[0]))[:cap]
        mass=dict(entries);supports.append(sorted(mass))
    good=sum(v for k,v in mass.items() if decision(k))
    return dict(retained_mass=str(Fraction(sum(mass.values()),scale)),success_lower=str(Fraction(good,scale)),failure_upper=str(1-Fraction(good,scale))),supports

def project_signature(mask,n,chosen):
    """Keep selected detector bits and the one logical bit; all other syndromes marginalized."""
    return sum(((mask>>j)&1)<<i for i,j in enumerate(chosen))|(((mask>>n)&1)<<len(chosen))

def projected_locations(locations,n,chosen):
    if type(n)is not int or not chosen or len(set(chosen))!=len(chosen) or any(type(j)is not int or not 0<=j<n for j in chosen):raise ValueError("projection")
    return [[(project_signature(k,n,chosen),p) for k,p in loc] for loc in locations]

def dense_lower(locs,bits,scale=1<<31):
    """Exact int64 fixed-point lower mass. No product/sum overflows: <=scale²."""
    import numpy as np
    if type(bits)is not int or not 1<=bits<=15 or type(scale)is not int or not 1<=scale<=1<<31:raise ValueError("dense bounds")
    N=1<<bits;index=np.arange(N,dtype=np.int64);v=np.zeros(N,dtype=np.int64);v[0]=scale
    for loc in locs:
        if any(type(s)is not int or not 0<=s<N or type(p)is not int or not 0<=p<=scale for s,p in loc) or sum(p for _,p in loc)>scale:raise ValueError("channel")
        acc=np.zeros_like(v)
        for s,p in loc:
            acc[index^s]+=v*p
        v=acc//scale
    return v

def dense_claim(mass,decision,scale):
    import numpy as np
    if len(mass)!=2*len(decision) or any(x not in (0,1) for x in decision):raise ValueError("decision")
    good=int(np.sum(mass[np.arange(len(decision))+np.asarray(decision,dtype=np.int64)*len(decision)]))
    return dict(retained_mass=str(Fraction(int(mass.sum()),scale)),success_lower=str(Fraction(good,scale)),failure_upper=str(1-Fraction(good,scale)))
