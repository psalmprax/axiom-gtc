import numpy as np
from axiom_gtc.conditional_information_memory_r33 import *
def test_packed_count_exact_and_budget():
    rng=np.random.default_rng(927);train=rng.integers(8,size=3000);tables=build_counts(train,5);tokens=rng.integers(8,size=(9,7));c=context_counts(tables,tokens).reshape(9,7,6,27)
    for b in range(9):
        for j in range(7):
            assert np.array_equal(c[b,j,0],np.bincount(train,minlength=27))
            for k in range(1,6):
                ref=np.zeros(27)
                if j+1>=k:
                    context=tokens[b,j-k+1:j+1]
                    for end in range(k,len(train)):
                        if np.array_equal(train[end-k:end],context):ref[train[end]]+=1
                assert np.array_equal(c[b,j,k],ref)
    for mode in ('information','frequency'):
        p=budget_tables(tables,4000,mode);assert sum(t.nbytes for t in p)<=4000
        out=context_counts(p,tokens)
        for style in ('witten-bell','discount'):
            pred=hierarchical(out,np.zeros(3),style);assert np.all(pred>0) and np.max(abs(pred.sum(1)-1))<1e-12
def test_gate_calibration_uses_only_fit_select():
    rng=np.random.default_rng(73);p=rng.dirichlet(np.ones(27),size=200);q=rng.dirichlet(np.ones(27),size=200);stats=rng.normal(size=(200,4));y=rng.integers(27,size=200);fit=np.arange(80);sel=np.arange(80,140)
    g,_=gate_fit([p,q],stats,y,fit,sel);pred,w=gate_predict([p,q],stats,g)
    assert np.max(abs(pred.sum(1)-1))<1e-12 and np.max(abs(w.sum(1)-1))<1e-12
    y2=y.copy();y2[140:]=rng.integers(27,size=60);g2,_=gate_fit([p,q],stats,y2,fit,sel);assert g==g2

def test_fm_automaton_exact_counts_and_native():
    from pathlib import Path
    rng=np.random.default_rng(42);train=rng.integers(10,size=1000);tables=build_counts(train,6);tok=rng.integers(10,size=(7,11));ref=context_counts(tables,tok);a,_=build_automaton(train,6,bounded=False)
    assert np.array_equal(a.context_counts(tok),ref)
    lib=Path(__file__).resolve().parents[1]/'native/continuum_phase/bin/linux-x86_64/libcontext_automaton_r33.so'
    fm=ReverseFMContext.build(train,128);bp=BitplaneFMContext.from_reverse(fm,256)
    assert np.array_equal(fm.context_counts(tok,6),ref)
    assert np.array_equal(bp.context_counts(tok,6),ref)
    if lib.exists():
        assert np.array_equal(fm.context_counts(tok,6,lib),ref)
        assert np.array_equal(bp.context_counts(tok,6,lib),ref)
        assert np.array_equal(CompactContextAutomaton.from_automaton(a).context_counts(tok,lib),ref)
        for k,t in enumerate(tables):assert np.array_equal(bitplane_query_keys(bp,t.keys,k,lib),t.dense(t.keys))
