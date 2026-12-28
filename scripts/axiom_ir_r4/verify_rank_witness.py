"""Independent Python rank calculation over exact basis branch value rows.
Proves no affine relation at the recorded fixed transcript, conditional on the
C++ value replay producing actual source branch rows. Does not verify replay.
"""
import collections,gzip,sys,json,hashlib
from pathlib import Path
T=(881,877,867,898,866,852,863,873,899,884,857,886)
p=Path(sys.argv[1]); data=collections.defaultdict(dict)
for line in gzip.open(p,'rt'):
    cp,q,row=line.split();cp,q=int(cp),int(q)
    if cp not in [123063890,147752384] or not 0<=q<900 or len(row)!=1024 or set(row)-{'0','1'} or q in data[cp]:raise ValueError('bad witness row')
    data[cp][q]=int(row,2)
assert set(data)=={123063890,147752384}
results=[]
for cp,rows in sorted(data.items()):
    assert len(rows)==900
    basis={}
    def add(x):
        while x:
            h=x.bit_length()-1
            if h not in basis:basis[h]=x;return 1
            x^=basis[h]
        return 0
    add((1<<1024)-1)
    for q in range(900):
        if q not in T:add(rows[q])
    rest=len(basis); flags=[add(rows[q]) for q in T]
    assert all(flags),flags
    results.append(dict(cut=cp,rest_rank=rest,with_target_rank=len(basis),rank_increment=sum(flags)))
print(json.dumps(dict(samples=1024,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),results=results),indent=2))
