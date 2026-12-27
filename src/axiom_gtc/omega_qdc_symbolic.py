"""Experimental clean product-chain lowering of nonlinear oracle specifications."""
def bits(m):
    while m:
        v=m&-m;m^=v;yield v.bit_length()-1

def lower_symbolic(p,factors=()):
    n=p['inputs'];data=n+len(p['outputs']);shared={};g=[];peak=data
    def compute(cs,target,work):
        nonlocal peak
        cs=list(cs)
        if len(cs)<=2:
            return [({0:'X',1:'CX',2:'CCX'}[len(cs)],*cs,target)]
        tmp=list(range(work,work+len(cs)-2));peak=max(peak,work+len(tmp))
        prefix=[('CCX',cs[0],cs[1],tmp[0])]
        for j in range(2,len(cs)-1):prefix.append(('CCX',tmp[j-2],cs[j],tmp[j-1]))
        return prefix+[('CCX',tmp[-1],cs[-1],target)]+prefix[::-1]
    pref=[]
    for j,m in enumerate(factors):
        if m in shared or not 0<m<1<<n or not 2<=m.bit_count()<=12:raise ValueError('shared factor')
        q=data+j;shared[m]=q
    work=data+len(shared);peak=max(peak,work)
    for m,q in shared.items():pref+=compute(bits(m),q,work)
    g+=pref
    def controls(m):
        fs=[f for f in shared if m&f==f]
        if fs:
            f=max(fs,key=lambda f:(f.bit_count(),-f));return [*bits(m^f),shared[f]]
        return list(bits(m))
    for j,t in enumerate(p['outputs']):
        for m in t:g+=compute(controls(m),n+j,work)
    for m in p['phase']:
        cs=controls(m)
        if len(cs)<=3:g.append(({0:'G4',1:'Z',2:'CZ',3:'CCZ'}[len(cs)],*cs))
        else:
            peak=max(peak,work+1);c=compute(cs[:-1],work,work+1);g+=c+[('CZ',work,cs[-1])]+c[::-1]
    g+=pref[::-1]
    return peak,g
