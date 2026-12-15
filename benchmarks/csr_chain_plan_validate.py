"""Independent exact oracle, ownership, budget rejection and concurrent reuse."""
from csr_chain_plan_ab import *
from concurrent.futures import ThreadPoolExecutor
import sys


def run(path):
    old,create,execute,free=plan_bind(path)
    def make(dims,mats):
        data,args=descriptors(dims,mats);h=H();payload=SZ()
        assert create(*args,C.byref(h),C.byref(payload))==0
        return data,args,h,payload.value
    def compare(h,work,dims,mats,v):
        x=(I64*len(v))(*v);out=(I64*dims[0])(*([99]*dims[0]))
        assert execute(h,x,len(v),work,out,len(out))==0
        assert list(out)==oracle(dims,mats,v)
    rng=random.Random(921781)
    for i in range(500):
        dims=[rng.randint(1,20) for _ in range(rng.randint(2,7))]
        mats,v=fixture(dims,rng.randint(0,40),rng.randrange(10**8))
        data,args,h,payload=make(dims,mats)
        try:
            work=args[-1]
            assert payload<=sum(4*(m+1)+12*len(a) for m,a in zip(dims,mats))
            for _ in range(3):compare(h,work,dims,mats,[rng.randint(-3,3) for _ in range(dims[-1])])
            x=(I64*len(v))(*v);out=(I64*dims[0])(*([99]*dims[0]))
            for badwork,badlen in [(max(0,work-1),len(v)),(work,len(v)-1)]:
                if badwork==work and badlen==len(v):continue
                assert execute(h,x,badlen,badwork,out,len(out))==1
                assert list(out)==[99]*dims[0]
            # Overwrite original coefficient and offset arrays after creation.
            for rp,ci,val,n in data:
                for j in range(n):val[j]=0;ci[j]=0
                for j in range(len(rp)):rp[j]=0
            compare(h,work,dims,mats,v)
        finally:free(h)
    dims=[128,64,256,32];mats,v=fixture(dims,3,4712);data,args,h,payload=make(dims,mats)
    try:
        vs=[[random.Random(193+i*977+j).randint(-3,3) for j in range(dims[-1])] for i in range(320)]
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda v:compare(h,args[-1],dims,mats,v),vs))
    finally:free(h)
    # Left empty matrix must not hide an overflowing right-stage action.
    dims=[1,1,1];mats=[[],[((0,0),2**63-1)]];data,args,h,_=make(dims,mats)
    try:
        out=(I64*1)(99);x=(I64*1)(2)
        assert execute(h,x,1,1,out,1)==1 and out[0]==99
        x[0]=-(2**63);assert execute(h,x,1,1,out,1)==1 and out[0]==99
        x[0]=0;assert execute(h,x,1,1,out,1)==0 and out[0]==0
    finally:free(h)
    # Creation failures must leave both outputs unchanged.
    dims=[2,2];mats=[[((0,0),1),((0,1),2)]];data,args=descriptors(dims,mats)
    h=H(1);payload=SZ(99)
    assert create(*args[:-1],1,C.byref(h),C.byref(payload))==1 and h.value==1 and payload.value==99
    data[0][1][1]=0
    assert create(*args,C.byref(h),C.byref(payload))==1 and h.value==1 and payload.value==99
    data[0][1][1]=1;data[0][2][0]=-(2**63)
    assert create(*args,C.byref(h),C.byref(payload))==1 and h.value==1 and payload.value==99
    print('500 patterns x 4 exact oracle checks, 320 concurrent shared-plan checks; ownership, work, lengths, overflow and creation sentinels passed')

if __name__=='__main__':run(sys.argv[1])
