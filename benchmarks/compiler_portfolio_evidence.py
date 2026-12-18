import json
import numpy as np
from axiom_gtc.linear_circuit import synthesize_linear
from axiom_gtc.compiler_portfolio import select_compiler
def main():
    rng=np.random.default_rng(77)
    for n,o in ((32,32),(64,64),(128,64)):
        w=rng.integers(-4,5,(o,n),dtype=np.int8);w[:,:n//2]=1
        c=synthesize_linear(w);a=rng.integers(-128,128,(32,n),dtype=np.int64);b=rng.integers(-128,128,(64,n),dtype=np.int64)
        _,r=select_compiler(w,c,a,b,host_tuned=True)
        print(json.dumps(dict(kind='compiler_portfolio',shape=[64,n,o],operations=c.operations,**r)),flush=True)
if __name__=='__main__':main()
