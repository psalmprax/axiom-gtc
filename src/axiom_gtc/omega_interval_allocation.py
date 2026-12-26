"""Exact interval coloring for fixed, half-open scratch lifetimes."""
from heapq import heappop,heappush

def allocate(intervals):
    active=[];free=[];next_slot=0;result=[];last={};peak=0;witness=None
    for q,a,b,kind in sorted(intervals,key=lambda r:(r[1],r[2],r[0])):
        if not 0<=a<b or q in last and last[q]>a or kind not in ("HMR","ZERO","END"):raise ValueError("invalid lifetime")
        last[q]=b
        while active and active[0][0]<=a:
            _,slot=heappop(active);heappush(free,slot)
        if free:slot=heappop(free)
        else:slot=next_slot;next_slot+=1
        heappush(active,(b,slot))
        result.append((q,a,b,kind,slot))
        if len(active)>peak:peak=len(active);witness=a
    return {"slots":next_slot,"peak":peak,"witness":witness,"allocation":result}
