"""Fresh untrained depth-3 expression challenge on frozen learned primitive kernels."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from benchmark_r37_stem_composition import ROOT,OPS,ALPHABET,word,op,independent_parser,labels_logits,from_archived,from_common,sha,BATCH
from benchmark_r37_stem_learned_composition import kernel

def generate():
    rng=np.random.default_rng(37370);pool=list(itertools.product(range(8),range(8),range(8),range(8),range(3)))
    rows=[]
    for triple in itertools.product(OPS,repeat=3):
        rows.extend((*triple,*pool[i]) for i in rng.choice(len(pool),24,replace=False))
    assert len(rows)==len(set(rows))==5184
    return rows

def encode(row):
    x,y,z,a,b,c,d,k=row
    return f'{word(a)} {x} {word(b)} {y} {word(c)} {z} {word(d)} {"cde"[k]} '

def labels(rows):
    out=[]
    for row in rows:
        x,y,z,a,b,c,d,k=row
        v=op(y,op(x,a,b),c)
        exact=(op(z,v,d)>>(2-k))&1
        # Independently obtain intermediate by querying all bits via existing ripple parser.
        bits=''.join('b' if independent_parser(f'{word(a)} {x} {word(b)} {y} {word(c)} {query} ') else 'a' for query in 'cde')
        check=independent_parser(f'{bits} {z} {word(d)} i aaa {"cde"[k]} ')
        assert exact==check
        out.append(exact+1)
    return np.array(out)

def composed_prob(table,p,rows):
    idx={o:i for i,o in enumerate(OPS)};out=[]
    for x,y,z,a,b,c,d,k in rows:
        one=p[idx[x],a,b]
        two=one@p[idx[y],:,c,:]
        assert abs(two.sum()-1)<1e-12
        out.append(two@table[idx[z],:,d,k])
    p1=np.clip(np.array(out),0,1)
    return np.stack((1-p1,p1),1)
def independent_reference(table,p,rows):
    idx={o:i for i,o in enumerate(OPS)};out=[]
    for x,y,z,a,b,c,d,k in rows:
        v=0.
        for i,j in itertools.product(range(8),range(8)):
            v+=p[idx[x],a,b,i]*p[idx[y],i,c,j]*table[idx[z],j,d,k]
        out.append(v)
    return np.array(out)
def metric(logits,rows,y):
    logits=np.asarray(logits,float);z=logits-logits.max(1,keepdims=True)
    nll=float(np.mean(np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y]))
    hit=logits.argmax(1)==y
    fam={''.join(c):float(hit[np.array([r[:3]==c for r in rows])].mean()) for c in sorted(set(r[:3] for r in rows))}
    return dict(nll=nll,perplexity=float(np.exp(nll)),accuracy=float(hit.mean()),balanced_accuracy=float(np.mean([hit[y==k].mean() for k in (1,2)])),
                macro_triple_accuracy=float(np.mean(list(fam.values()))),families=fam,targets=len(rows))

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panel',required=True,type=int);q.add_argument('--common',action='store_true');a=q.parse_args()
    rows=generate();y=labels(rows);tokens=np.array([[ALPHABET.index(c) for c in encode(r)] for r in rows]);assert tokens.shape==(len(rows),24)
    panels=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))['rows']
    source=ROOT/'benchmarks/r37_stem'/f'{"common-composed" if a.common else "composed"}{a.panel}'
    receipt=json.loads((source/'receipt.json').read_text());panel=panels[a.panel];result=dict(seed=37370,dataset_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),rows=[])
    for arm in receipt['rows'][0]['arms']:
        w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256']
        m=(from_common(panel,arm['arm'],receipt['rows'][0]['discovery'])[0] if a.common else from_archived(panel,arm['arm'])[0]);m.w=dict(np.load(w,allow_pickle=False));table,p=kernel(m)
        assert hashlib.sha256(table.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
        t=time.perf_counter();q=composed_prob(table,p,rows);elapsed=time.perf_counter()-t
        max_err=float(np.max(abs(q[:,1]-independent_reference(table,p,rows))));assert max_err<1e-12
        t=time.perf_counter();logits=np.concatenate([m.forward(tokens[i:i+BATCH])[:,-1,1:3] for i in range(0,len(rows),BATCH)]);direct_sec=time.perf_counter()-t
        l=logits-logits.max(1,keepdims=True);p0=np.exp(l);p0/=p0.sum(1,keepdims=True)
        rr=dict(arm=arm['arm'],checkpoint_sha256=sha(w),kernel_sha256=arm['kernel_sha256'],composed=metric(labels_logits(q),rows,y),direct=metric(labels_logits(p0),rows,y),composition_seconds=elapsed,direct_seconds=direct_sec,kernel_seconds_excluded=arm['kernel_seconds'],independent_marginalization_error=max_err)
        result['rows'].append(rr);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('DEPTH3',a.panel,arm['arm'],rr['composed']['accuracy'],rr['direct']['accuracy'],flush=True)
if __name__=='__main__':main()
