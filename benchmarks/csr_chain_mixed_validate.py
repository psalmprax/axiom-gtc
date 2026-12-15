"""Independent exact oracle and old/new rejection equivalence for all lanes and mixed widths."""
from csr_chain_projected_ab import *
import sys


def run(old,new):
    rng=random.Random(974122)
    comparisons=rejections=0
    # Full batch-count coverage, nontrivial masked tails and compact row scatter.
    configs=[]
    for lanes in range(1,129):
        dims=[8,17,5];mats,_=fixture(dims,20,993+lanes)
        configs.append((dims,mats,lanes,3))
    # Compact and noncompact narrow prefixes, actual maximum discovery,
    # single widening, failure after prefix, and whole-chain cancellation.
    for lanes in (32,48,64,96,128):
        for left in (1,1<<25,1<<50,1<<60):
            dims=[16,16,16,16]
            mats=[[((i,j),left) for i in range(16) for j in range(16)],
                  [((i,j),(-1 if j%2 else 1)) for i in range(16) for j in range(16)],
                  [((i,j),1 if i%2 else -1) for i in range(16) for j in range(16)]]
            configs.append((dims,mats,lanes,2))
            dims=[16,100,16]
            mats=[[((i,j),left) for i in range(16) for j in range(16)]+[((15,99),left)],
                  [((i,j),1) for i in range(16) for j in range(16)]]
            configs.append((dims,mats,lanes,3))
    # Force successful narrow prefix followed by int64 rejection, despite
    # an exact result that could fit due to cancellation.
    for lanes in (32,48,64,96,128):
        dims=[16,16,16]
        mats=[[((i,j),1<<60) for i in range(16) for j in range(16)],
              [((i,j),1) for i in range(16) for j in range(16)]]
        configs.append((dims,mats,lanes,2))
    for dims,mats,lanes,mag in configs:
        data,args=descriptors(dims,mats);work=args[-1]
        ins=sorted({j for (_,j),v in mats[-1]});active=sorted({i for (i,_),v in mats[0]})
        outs=active if len(active)<=dims[0]//4 else list(range(dims[0]))
        for projected in (False,True):
            indices=ins if projected else list(range(dims[-1]));targets=outs if projected else list(range(dims[0]))
            vs=[[rng.randint(-mag,mag) if j in indices else 0 for j in range(dims[-1])] for _ in range(lanes)]
            # Include zero and signed values, particularly in the last lane.
            vs[0]=[0]*dims[-1];vs[-1]=[mag if j in indices else 0 for j in range(dims[-1])]
            x=(I64*(len(indices)*lanes))(*(v[i] for i in indices for v in vs))
            expected=[oracle(dims,mats,v) for v in vs];statuses=[]
            for path in (old,new):
                _,dense_create,_,free=plan_bind(path);pc,coord,pe=projected_bind(path);be=batch_bind(path)
                create,execute=(pc,pe) if projected else (dense_create,be)
                h=H();pay=SZ();assert create(*args,C.byref(h),C.byref(pay))==0
                try:
                    if projected:assert coordinates(coord,h)==(indices,targets)
                    y=(I64*(len(targets)*lanes))(*([99]*(len(targets)*lanes)))
                    status=execute(h,x,lanes,len(x),work*lanes,y,len(y));statuses.append(status)
                    if status==0:
                        assert list(y)==[v[i] for i in targets for v in expected],(dims,lanes,projected)
                        comparisons+=lanes
                    else:
                        assert status==1 and list(y)==[99]*len(y)
                        rejections+=1
                    if len(x):
                        previous=x[-1];x[-1]=-(2**63)
                        for j in range(len(y)):y[j]=99
                        assert execute(h,x,lanes,len(x),work*lanes,y,len(y))==1 and list(y)==[99]*len(y)
                        x[-1]=previous
                finally:free(h)
            assert statuses[0]==statuses[1],(dims,lanes,projected,statuses)
    print(len(configs),'configurations;',comparisons,'exact vector comparisons across old/new dense/projected;',rejections,'unchanged arithmetic rejections; all INT64_MIN checks passed')

if __name__=='__main__':run(*sys.argv[1:])
