"""Circuit-detector construction using both measured stabilizer histories.

The final data readout is in a single basis; only that basis contributes a
final boundary detector. The other basis contributes its physically
measured extraction information, not an unavailable terminal syndrome.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from .streamed_information_qec import quotient,project
from .information_css_schedule import event_signatures,domain_size

@dataclass(frozen=True)
class DetectorView:
    code:object
    response:object
    positions:tuple
    history_positions:tuple
    rounds:int
    axis:str
    joint:bool
    obs_width:int
    logical_shift:int
    @property
    def width(self):return self.rounds*self.obs_width+len(self.positions)
    def logical(self,j):return (j>>self.logical_shift)&((1<<self.code.k)-1)
    def observed(self,h):return h if self.joint else project(h,self.history_positions)
    def terminal(self,j):return project(self.response(j),self.positions)
    def error_column(self,h,j,t):
        local=self.observed(h)
        next_full=self.observed(self.response(j))^local
        if t==self.rounds-1:
            next_full=self.terminal(j)^project(h,self.positions)
        d=(local<<(self.obs_width*t))|(next_full<<(self.obs_width*(t+1)))
        return d,self.logical(j)
    def readout_column(self,q):
        j=quotient(self.code,1<<q,0) if self.axis=='X' else quotient(self.code,0,1<<q)
        return self.terminal(j)<<(self.obs_width*self.rounds),self.logical(j)
    def observation(self,ys,j):
        if len(ys)!=self.rounds:raise ValueError("round count")
        p=d=0
        for t,y in enumerate(ys):
            v=self.observed(y);d|=(v^p)<<(self.obs_width*t);p=v
        d|=(self.terminal(j)^project(ys[-1],self.positions))<<(self.obs_width*self.rounds)
        return d,self.logical(j)

def detector_view(s,response,axis,rounds,joint=True):
    if axis not in ('X','Z') or not 1<=rounds<=16:raise ValueError("detector domain")
    c=s.code;positions=[];history=[]
    for i,op in enumerate(s._ops):
        if op.kind=='readout':
            q=1<<op.wires[0];x,z=s._pullback(q if op.basis=='X' else 0,q if op.basis=='Z' else 0,i)
            if (axis=='X' and z and not x) or (axis=='Z' and x and not z):positions.append(op.obs);history.append(op.obs)
            elif not(x or z) and ((axis=='X' and op.basis=='Z') or (axis=='Z' and op.basis=='X')):history.append(op.obs)
    pos=tuple(sorted(positions))
    hist=tuple(sorted(history))
    return DetectorView(c,response,pos,hist,rounds,axis,joint,s.obs_limit if joint else len(hist),len(c.sx)+len(c.sz)+(c.k if axis=='Z' else 0))

def categorical_columns(s,view,p,events=None):
    """Exact marginal grouping; distinct outcomes remain categorical in samples.

    Return per-location maps for exact low-order audits and independent-column
    parity marginals for BP+OSD. Zero-detector logical faults are retained in
    the former, not silently given to a decoder as observations.
    """
    if events is None:events=event_signatures(s)
    groups=defaultdict(Counter)
    for e in events:
        if not p[e.kind]:continue
        for t in range(view.rounds):
            d,v=view.error_column(e.history,e.joint,t)
            if d or v:groups[t,e.location,e.kind][(d,v)]+=1
    loc=[]
    for (_,_,kind),counts in sorted(groups.items()):
        loc.append({k:p[kind]*n/domain_size(kind) for k,n in counts.items()})
    for q in range(s.n):
        d,v=view.readout_column(q)
        if p['readout'] and (d or v):loc.append({(d,v):p['readout']})
    parity={}
    for alts in loc:
        for k,r in alts.items():parity[k]=parity.get(k,1.)*(1-2*r)
    return loc,{k:(1-v)/2 for k,v in parity.items()}
