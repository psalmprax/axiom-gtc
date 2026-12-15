"""Seeded rectangular chain oracle checks and aggregate-work rejection."""
from csr_chain_ab import *
import sys
from concurrent.futures import ThreadPoolExecutor

f,g=bind(sys.argv[1])
def check(seed):
    rng=random.Random(seed)
    dims=[rng.randint(1,16) for _ in range(rng.randint(2,9))]
    mats,v=fixture(dims,rng.randint(0,40),seed+72314)
    expected=oracle(dims,mats,v)
    baseline,candidate=prepare(dims,mats,v,f,g)
    assert list(baseline())==list(candidate())==expected
    length=len(mats); data=[csr(m,a) for m,a in zip(dims,mats)]
    rows=(PU*length)(*(a[0] for a in data));cols=(PU*length)(*(a[1] for a in data));vals=(PI*length)(*(a[2] for a in data));counts=(SZ*length)(*(a[3] for a in data))
    shape=(SZ*len(dims))(*dims); x=(I64*len(v))(*v);out=(I64*dims[0])(*([99]*dims[0]));work=sum(counts)
    if work:
        assert g(length,shape,rows,cols,vals,counts,x,len(v),work-1,out,dims[0])==1
        assert list(out)==[99]*dims[0]
    assert g(length,shape,rows,cols,vals,counts,x,len(v),work,out,dims[0])==0
    assert list(out)==expected

for seed in range(500):check(seed)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(check,range(500,820)))
print('500 seeded chains and 320 concurrent independent chains passed, including work rejection and recovery')
