"""Independent integer oracle and transactional batch rejection tests."""
from csr_chain_batch_ab import *
from concurrent.futures import ThreadPoolExecutor
import sys

def run(path):
    _,create,execute,free=plan_bind(path);batch=batch_bind(path)
    rng=random.Random(582109)
    comparisons=0
    for case in range(500):
        dims=[rng.randint(1,12) for _ in range(rng.randint(2,7))]
        mats=[[((i,j),rng.choice((-5,-2,1,3))) for i in range(m) for j in range(n) if rng.random()<0.3] for m,n in zip(dims,dims[1:])]
        data,args=descriptors(dims,mats);work=args[-1];h=H();payload=SZ()
        assert create(*args,C.byref(h),C.byref(payload))==0
        try:
            lanes=(1,3,4,8,16,17,128)[case%7]
            vs=[[rng.randint(-3,3) for _ in range(dims[-1])] for _ in range(lanes)]
            if case%7==0:vs[0]=[0]*dims[-1]
            expected=[oracle(dims,mats,v) for v in vs]
            inp=(I64*(dims[-1]*lanes))(*(v[i] for i in range(dims[-1]) for v in vs));out=(I64*(dims[0]*lanes))(*([99]*(dims[0]*lanes)))
            def call(w=work*lanes,ln=lanes,il=len(inp),ol=len(out)):
                return batch(h,inp,ln,il,w,out,ol)
            if work:
                assert call(work*lanes-1)==1 and list(out)==[99]*len(out)
            for opts in ({'ln':0},{'ln':129},{'il':len(inp)-1},{'ol':len(out)-1}):
                assert call(**opts)==1 and list(out)==[99]*len(out)
            old=inp[0];inp[0]=-(2**63)
            assert call()==1 and list(out)==[99]*len(out)
            inp[0]=old
            assert call()==0
            assert list(out)==[v[i] for i in range(dims[0]) for v in expected]
            comparisons+=lanes
        finally:free(h)
    dims=[1,1,1];mats=[[((0,0),2**31)]]*2;data,args=descriptors(dims,mats);h=H();payload=SZ();assert create(*args,C.byref(h),C.byref(payload))==0
    try:
        for lanes in (1,4,8,16,17,128):
            inp=(I64*lanes)(*([1]*lanes));out=(I64*lanes)(*([99]*lanes))
            inp[-1]=2
            assert batch(h,inp,lanes,lanes,2*lanes,out,lanes)==1 and list(out)==[99]*lanes
            inp[-1]=1;assert batch(h,inp,lanes,lanes,2*lanes,out,lanes)==0 and list(out)==[2**62]*lanes
        def concurrent(q):
            x=(I64*16)(*([q%2]*16));y=(I64*16)()
            assert batch(h,x,16,16,32,y,16)==0 and list(y)==[q%2*2**62]*16
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(concurrent,range(320)))
    finally:free(h)
    print('500 batch patterns,',comparisons,'vector oracles; 320 concurrent batches; limits, INT64_MIN and late-overflow sentinels passed')

if __name__=='__main__':run(sys.argv[1])
