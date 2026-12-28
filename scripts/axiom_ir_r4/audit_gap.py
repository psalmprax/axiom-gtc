"""Exact source touch and lifetime occupancy screen for pinned KMB and ledger."""
import collections,hashlib,json,os,struct,sys
from pathlib import Path
import numpy as np
TARGETS=(881,877,867,898,866,852,863,873,899,884,857,886)
SOURCE_SHA='b0d6efe9c019cb80ab3f8efd3cade0ae501accecb15d67bd71b49908f8004637'
LEDGER_SHA='e076ac1a68d7bf4abe7db371d513e00965902734609ae6fdad14f65f2e3f4388'

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main(path,ledger):
    if sha(path)!=SOURCE_SHA or sha(ledger)!=LEDGER_SHA:raise ValueError('input hash mismatch')
    with open(path,'rb') as p:
        p.seek(16);version,nq,nb,nr=struct.unpack('<4I',p.read(16));assert version==2 and nq==900;p.seek(104)
        for _ in range(nr):k,n=struct.unpack('<QQ',p.read(16));assert k==0;p.seek(n,1)
        secs={}
        while p.tell()<os.stat(path).st_size:
            k,n=struct.unpack('<QQ',p.read(16));assert k not in secs;secs[k]=(p.tell(),n);p.seek(n,1)
    a={k:np.memmap(path,mode='r',dtype='u1' if k==1 else '<u4',offset=secs[k][0],shape=(secs[k][1]//(1 if k==1 else 4),)) for k in range(1,10)}
    lo_scan,hi_scan=122817870,149631620
    last={w:lo_scan-1 for w in TARGETS};gaps={w:(0,-1,-1) for w in TARGETS};offset=[0]*4
    for lo in range(0,hi_scan,1<<20):
        c=a[1][lo:min(hi_scan,lo+(1<<20))];idx=np.arange(lo,lo+len(c),dtype=np.int64);chunk=collections.defaultdict(list)
        for ar,cols in [(1,[7]),(2,[5,6]),(3,[2,3,4])]:
            m=(c&48)==ar*16;n=int(m.sum());beg=offset[ar];offset[ar]+=n
            if lo+len(c)<=lo_scan:continue
            qidx=idx[m]
            for col in cols:
                wires=a[col][beg:beg+n];mask=np.isin(wires,TARGETS)&(qidx>=lo_scan)
                z=wires[mask];js=qidx[mask]
                for w in set(z.tolist()):chunk[w].append(js[z==w])
        for w,rs in chunk.items():
            positions=np.unique(np.concatenate(rs));delta=np.diff(positions,prepend=last[w]);best=int(delta.argmax());g=int(delta[best])
            if g>gaps[w][0]:gaps[w]=(g,int(positions[best]-g),int(positions[best]))
            last[w]=int(positions[-1])
    L=max(g[1] for g in gaps.values())+1;H=min(g[2] for g in gaps.values());assert (L,H)==(123063890,147752384)
    intervals=[(int(w),int(l),int(h),t) for w,l,h,t in map(str.split,Path(ledger).read_text().splitlines())]
    for w in TARGETS:assert any(v==w and l<=L and H<=h for v,l,h,t in intervals)
    D=collections.Counter();freq=collections.Counter();D[L]=0;D[H]=0
    for _,l,h,_ in intervals:D[l]+=1;D[h]-=1
    live=over=gap_over=outside_peak=0;prev=None
    for i in sorted(D):
        if prev is not None:
            if live>49:over+=i-prev
            if L<=prev and i<=H:
                freq[live]+=i-prev
                if live>49:gap_over+=i-prev
            else:outside_peak=max(outside_peak,live)
        live+=D[i];prev=i
    # First post-gap instructions read target wires before later HMR cleanup.
    assert all(int(x)==160 for x in a[1][H:H+12])
    return dict(source_sha256=SOURCE_SHA,ledger_sha256=LEDGER_SHA,source_instructions=len(a[1]),intervals=len(intervals),target_wires=TARGETS,shared_untouched_gap=[L,H],untouched_instructions=H-L,per_wire_touch_gaps={w:dict(last_touch=g[1],next_touch=g[2]) for w,g in sorted(gaps.items())},total_over49=over,gap_over49=gap_over,remaining_over49_if_all_12_freed=over-gap_over,outside_peak=outside_peak,gap_live_histogram=dict(sorted(freq.items())),first_post_gap_target_use_opcode=160)
if __name__=='__main__':print(json.dumps(main(sys.argv[1],sys.argv[2]),indent=2))
