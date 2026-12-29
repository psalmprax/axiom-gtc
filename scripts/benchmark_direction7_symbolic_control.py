"""Strong non-neural table composition control learned solely from training labels."""
import argparse,hashlib,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import OPS,verify_values,ripple_word
from benchmark_r37_stem_composition import arrays
from benchmark_r37_stem_learned_composition import primitive_rows
from benchmark_r39_proof_training import generate,dh

def learn_table():
    rows=primitive_rows();y=arrays(rows)[1][:,-1]-1;t=np.zeros((6,8,8),dtype=np.int64);seen=set()
    for (op,_,a,b,_,j),label in zip(rows,y):
        key=(op,a,b,j);assert key not in seen;seen.add(key);t[OPS.index(op),a,b]|=int(label)<<(2-j)
    assert len(seen)==6*8*8*3
    return t

def evaluate_table(e,xs,t):
    @lru_cache(None)
    def visit(q):
        if q[0]=='v':return xs[:,q[1]]
        if q[0]=='c':return np.full(len(xs),q[1],dtype=np.int64)
        return t[OPS.index(q[0]),visit(q[1]),visit(q[2])]
    return visit(e)
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args();t=learn_table();out={'table_sha256':hashlib.sha256(t.astype('<i8').tobytes()).hexdigest(),'training_bit_labels':1152,'learned_entries':384,'panels':[]}
    for seed in (41007,41008,41027,41028):
        rows=generate(seed,True);n=hits=0
        for e,x in rows:
            pred=evaluate_table(e,x,t);truth=verify_values(e,x);assert np.array_equal(truth,ripple_word(e,x));hits+=int(np.sum(pred==truth));n+=len(x)
        assert hits==n;out['panels'].append({'seed':seed,'dataset_sha256':dh(rows),'word_hits':hits,'words':n})
    print(out);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
