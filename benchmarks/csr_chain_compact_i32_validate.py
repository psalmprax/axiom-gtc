"""Check compact i32 proof boundary, fallback, and unchanged rejection against int64 baseline."""
from csr_chain_projected_ab import *
import sys


def run(old, new):
    rng=random.Random(938421)
    comparisons=0; rejected=0
    for trial in range(60):
        # 2 x 16x16 full stages: 512 stored terms, so the narrow
        # path is eligible for small magnitudes in both endpoint modes.
        dims=[16,16,16]
        if trial < 8:
            mats=[[((i,j),1 if trial%2==0 else (-1 if i%2 else 1)) for i in range(16) for j in range(16)]]*2
        else:
            mats=[sorted(((i,j),rng.choice((-3,-2,-1,1,2,3))) for i in range(16) for j in range(16)) for _ in range(2)]
        _,args=descriptors(dims,mats);work=args[-1]
        handles=[]
        try:
            for path in (old,new):
                _,dense_create,_,free=plan_bind(path);pc,coord,pe=projected_bind(path);be=batch_bind(path)
                for create,execute in ((dense_create,be),(pc,pe)):
                    h=H();pay=SZ();assert create(*args,C.byref(h),C.byref(pay))==0
                    handles.append((h,execute,free))
            lanes=(32,64,128)[trial%3]
            # Exact whole-chain bound 256*abs(x) for unit matrices.
            # At /256 the certificate accepts; one higher must fall back.
            if trial<8:
                mag=(2**31-1)//256 + (trial//2)%2
                vs=[[(-mag if lane%2 else mag)]*16 for lane in range(lanes)]
            else:
                mag=rng.choice((2,1000,2**25,2**40,2**55))
                vs=[[rng.randint(-mag,mag) for _ in range(16)] for _ in range(lanes)]
            x=(I64*(16*lanes))(*(v[i] for i in range(16) for v in vs))
            expected=[oracle(dims,mats,v) for v in vs]
            results=[]
            for h,execute,_ in handles:
                y=(I64*(16*lanes))(*([99]*(16*lanes)))
                status=execute(h,x,lanes,len(x),work*lanes,y,len(y))
                results.append(status)
                if status==0:
                    assert list(y)==[v[i] for i in range(16) for v in expected]
                    comparisons+=lanes
                else:
                    assert status==1 and list(y)==[99]*len(y)
                    rejected+=1
            assert len(set(results))==1, (trial,results)
            # Invalid value in a late lane must not publish any output.
            x[len(x)-1]=-(2**63)
            for h,execute,_ in handles:
                y=(I64*(16*lanes))(*([99]*(16*lanes)))
                assert execute(h,x,lanes,len(x),work*lanes,y,len(y))==1 and list(y)==[99]*len(y)
        finally:
            for h,_,free in handles:free(h)
    print('60 patterns: ',comparisons,'exact vector comparisons across old/new dense/projected; ',rejected,'arithmetic rejections; 240 INT64_MIN checks',sep='')
if __name__=='__main__':run(*sys.argv[1:])
