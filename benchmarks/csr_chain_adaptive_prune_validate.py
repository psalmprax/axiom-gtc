"""Differential and transactional checks of projected endpoint plans."""
from csr_chain_projected_ab import *
from concurrent.futures import ThreadPoolExecutor
import sys

def run(path):
    create,coord,execute=projected_bind(path);_,normal,single,free=plan_bind(path);batch=batch_bind(path)
    rng=random.Random(102382); comparisons=0
    for trial in range(500):
        dims=[rng.randint(1,20) for _ in range(rng.randint(2,7))]
        density=rng.choice((0,5,20,50,100));mats,_=fixture(dims,density,trial+817)
        data,args=descriptors(dims,mats);work=args[-1];h=H();pay=SZ()
        assert create(*args,C.byref(h),C.byref(pay))==0
        try:
            ins,outs=coordinates(coord,h);assert ins==sorted({j for (_,j),v in mats[-1]})
            active=sorted({i for (i,_),v in mats[0]});assert outs==(active if len(active)<=dims[0]//4 else list(range(dims[0])))
            # Native owns its projected coordinates and matrices.
            for rr,cc,vv,n in data:
                for j in range(n):cc[j]=999999;vv[j]=0
            lanes=(1,3,4,8,16,17,32,64,128)[trial%9]
            vectors=[[rng.randint(-2,2) if j in ins else 0 for j in range(dims[-1])] for _ in range(lanes)]
            packed=[v[j] for j in ins for v in vectors];expected=[oracle(dims,mats,v) for v in vectors]
            y=(I64*(len(outs)*lanes))(*([99]*(len(outs)*lanes)));x=(I64*len(packed))(*packed)
            def invoke(w=work*lanes):return execute(h,x,lanes,len(x),w,y,len(y))
            if work:
                assert invoke(work*lanes-1)==1 and list(y)==[99]*len(y)
            assert execute(h,x,0,len(x),work*lanes,y,len(y))==1 and list(y)==[99]*len(y)
            assert invoke()==0 and list(y)==[v[j] for j in outs for v in expected]
            comparisons+=lanes
            assert batch(h,x,lanes,len(x),work*lanes,y,len(y))==1
            assert single(h,x,len(x),work*lanes,y,len(y))==1
        finally:free(h)
    dims=[1,1,1];mats=[[((0,0),2**31)]]*2;data,args=descriptors(dims,mats);h=H();pay=SZ()
    assert create(*args,C.byref(h),C.byref(pay))==0
    def concurrent(i):
        lanes=(4,16,32,64,128,17,1)[i%7];x=(I64*lanes)(*([1]*lanes));y=(I64*lanes)(*([99]*lanes))
        x[lanes-1]=2
        assert execute(h,x,lanes,lanes,2*lanes,y,lanes)==1 and list(y)==[99]*lanes
        x[lanes-1]=-(2**63)
        assert execute(h,x,lanes,lanes,2*lanes,y,lanes)==1 and list(y)==[99]*lanes
        x[lanes-1]=1
        assert execute(h,x,lanes,lanes,2*lanes,y,lanes)==0 and list(y)==[2**62]*lanes
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(concurrent,range(320)))
    finally:free(h)
    # Empty final output must not hide an overflowing right stage.
    data,args=descriptors([1,1,1],[[],[((0,0),2**63-1)]]);h=H();pay=SZ();assert create(*args,C.byref(h),C.byref(pay))==0
    x=(I64*1)(2)
    try:assert execute(h,x,1,1,1,None,0)==1
    finally:free(h)
    print('500 patterns;',comparisons,'exact vector comparisons; 320 concurrent transactional calls; ownership, wrong-mode, empty output tests passed')
if __name__=='__main__':run(sys.argv[1])
