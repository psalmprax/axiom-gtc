"""Independent extended meet-in-middle proof to weight eight."""
from pathlib import Path
import json,sys,time
from benchmark_sparse_geometry_r16 import code_for
from axiom_gtc.sparse_geometry_qec import exact_distance_through,span_basis,reduce_word
def main(root):
    root=Path(root);out={}
    for arm in ('r15','risk','full64','distance'):
        c,r=code_for(root,arm);rows={}
        for name,stabs,checks in [('X',c.sx,c.sz),('Z',c.sz,c.sx)]:
            v=exact_distance_through(stabs,checks,64,8)
            if v['witness'] is not None:
                w=v['witness'];assert not any((w&q).bit_count()&1 for q in checks);assert reduce_word(w,span_basis(stabs))
            rows[name]=v
        out[arm]=rows;print(arm,[(a,v['lower'],v['upper']) for a,v in rows.items()],flush=True)
    (root/'distance-audit.json').write_text(json.dumps({'schema':'axiom.r16.extended-distance/v1','results':out,
        'semantics':'Exhaustive syndrome-coset equality meet-in-middle to weight eight, independent logical-witness replay; lower bound nine if no collision.'},indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
