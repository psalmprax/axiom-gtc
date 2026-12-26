"""Independently authored explicit propositional laws and matched negative controls.

No prior template generator, trained ranker, proof search, or benchmark scores
are used here. Positive certificates are hand-authored natural deductions.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

P,Q,R,S,F="P","Q","R","S","F"
def I(a,b):return ("I",a,b)
def A(a,b):return ("A",a,b)
def O(a,b):return ("O",a,b)
def N(a):return I(a,F)

def L(name,ty,body):return ("lam",name,ty,body)
def app(f,x):return ("app",f,x)
def pair(a,b):return ("pair",a,b)
def fst(x):return ("fst",x)
def snd(x):return ("snd",x)
def left(x,ty):return ("inl",x,ty)
def right(ty,x):return ("inr",ty,x)
def case(x,a,u,b,v):return ("case",x,a,u,b,v)
def absurd(ty,t):return ("absurd",ty,t)

def positives():
    # Fixed independent authored formulas/proof terms. This is not a
    # search-generated/filtered set and no random substitutions are applied.
    rows=[]
    def add(id,f,formula,proof):rows.append(dict(id=id,family=f,formula=formula,expected=True,certificate=proof))
    add("p01","disjunctive_transport",I(A(I(P,Q),I(R,S)),I(O(P,R),O(Q,S))),
        L("h",A(I(P,Q),I(R,S)),L("u",O(P,R),case("u","p",left(app(fst("h"),"p"),S),"r",right(Q,app(snd("h"),"r"))))))
    add("p02","negation_chain",I(A(I(P,Q),I(Q,R)),I(N(R),N(P))),
        L("h",A(I(P,Q),I(Q,R)),L("nr",N(R),L("p",P,app("nr",app(snd("h"),app(fst("h"),"p")))))))
    add("p03","de_morgan_disjunction",I(N(O(P,Q)),A(N(P),N(Q))),
        L("h",N(O(P,Q)),pair(L("p",P,app("h",left("p",Q))),L("q",Q,app("h",right(P,"q"))))))
    add("p04","de_morgan_disjunction",I(A(N(P),N(Q)),N(O(P,Q))),
        L("h",A(N(P),N(Q)),L("u",O(P,Q),case("u","p",app(fst("h"),"p"),"q",app(snd("h"),"q")))))
    add("p05","de_morgan_conjunction",I(O(N(P),N(Q)),N(A(P,Q))),
        L("h",O(N(P),N(Q)),L("u",A(P,Q),case("h","np",app("np",fst("u")),"nq",app("nq",snd("u"))))))
    add("p06","negative_translation",N(N(O(P,N(P)))),
        L("h",N(O(P,N(P))),app("h",right(P,L("p",P,app("h",left("p",N(P))))))))
    add("p07","triple_negation",I(N(N(N(P))),N(P)),
        L("h",N(N(N(P))),L("p",P,app("h",L("np",N(P),app("np","p"))))))
    add("p08","triple_negation",I(N(P),N(N(N(P)))),
        L("h",N(P),L("nnp",N(N(P)),app("nnp","h"))))
    add("p09","negative_translation",I(I(P,Q),I(N(N(P)),N(N(Q)))),
        L("h",I(P,Q),L("nnp",N(N(P)),L("nq",N(Q),app("nnp",L("p",P,app("nq",app("h","p"))))))))
    add("p10","disjunctive_transport",I(A(I(P,Q),I(Q,P)),I(O(P,R),O(Q,R))),
        L("h",A(I(P,Q),I(Q,P)),L("u",O(P,R),case("u","p",left(app(fst("h"),"p"),R),"r",right(Q,"r")))))
    add("p11","function_product_distribution",I(I(P,A(Q,R)),A(I(P,Q),I(P,R))),
        L("h",I(P,A(Q,R)),pair(L("p",P,fst(app("h","p"))),L("p",P,snd(app("h","p"))))))
    add("p12","function_product_distribution",I(A(I(P,Q),I(P,R)),I(P,A(Q,R))),
        L("h",A(I(P,Q),I(P,R)),L("p",P,pair(app(fst("h"),"p"),app(snd("h"),"p")))))
    add("p13","shared_premise",I(I(A(P,Q),R),I(I(P,Q),I(P,R))),
        L("h",I(A(P,Q),R),L("pq",I(P,Q),L("p",P,app("h",pair("p",app("pq","p")))))))
    add("p14","distributive_lattice",I(O(P,A(Q,R)),A(O(P,Q),O(P,R))),
        L("h",O(P,A(Q,R)),case("h","p",pair(left("p",Q),left("p",R)),"qr",pair(right(P,fst("qr")),right(P,snd("qr"))))))
    add("p15","distributive_lattice",I(A(O(P,Q),O(P,R)),O(P,A(Q,R))),
        L("h",A(O(P,Q),O(P,R)),case(fst("h"),"p",left("p",A(Q,R)),"q",case(snd("h"),"p",left("p",A(Q,R)),"r",right(P,pair("q","r"))))))
    add("p16","distributive_lattice",I(O(A(P,Q),A(P,R)),A(P,O(Q,R))),
        L("h",O(A(P,Q),A(P,R)),case("h","pq",pair(fst("pq"),left(snd("pq"),R)),"pr",pair(fst("pr"),right(Q,snd("pr"))))))
    add("p17","function_sum_distribution",I(I(O(P,Q),R),A(I(P,R),I(Q,R))),
        L("h",I(O(P,Q),R),pair(L("p",P,app("h",left("p",Q))),L("q",Q,app("h",right(P,"q"))))))
    add("p18","function_sum_distribution",I(A(I(P,R),I(Q,R)),I(O(P,Q),R)),
        L("h",A(I(P,R),I(Q,R)),L("u",O(P,Q),case("u","p",app(fst("h"),"p"),"q",app(snd("h"),"q")))))
    add("p19","continuation_negation",I(I(N(P),P),N(N(P))),
        L("h",I(N(P),P),L("np",N(P),app("np",app("h","np")))))
    add("p20","continuation_negation",I(I(P,N(P)),N(P)),
        L("h",I(P,N(P)),L("p",P,app(app("h","p"),"p"))))
    add("p21","continuation_negation",I(I(I(P,Q),P),N(N(P))),
        L("h",I(I(P,Q),P),L("np",N(P),app("np",app("h",L("p",P,absurd(Q,app("np","p"))))))))
    add("p22","branching_conjunction",I(O(I(P,Q),I(R,S)),I(A(P,R),O(Q,S))),
        L("h",O(I(P,Q),I(R,S)),L("u",A(P,R),case("h","pq",left(app("pq",fst("u")),S),"rs",right(Q,app("rs",snd("u")))))))
    add("p23","branching_conjunction",I(A(I(P,Q),I(R,S)),I(A(P,R),A(Q,S))),
        L("h",A(I(P,Q),I(R,S)),L("u",A(P,R),pair(app(fst("h"),fst("u")),app(snd("h"),snd("u"))))))
    add("p24","shared_premise",I(I(P,Q),I(I(Q,R),I(O(P,R),R))),
        L("pq",I(P,Q),L("qr",I(Q,R),L("u",O(P,R),case("u","p",app("qr",app("pq","p")),"r","r")))))
    add("p25","shared_premise",I(A(I(P,Q),I(A(P,Q),R)),I(P,R)),
        L("h",A(I(P,Q),I(A(P,Q),R)),L("p",P,app(snd("h"),pair("p",app(fst("h"),"p"))))))
    add("p26","continuation_negation",I(I(I(P,Q),R),I(Q,R)),
        L("h",I(I(P,Q),R),L("q",Q,app("h",L("p",P,"q")))))
    add("p27","continuation_negation",I(I(I(P,Q),R),I(N(P),R)),
        L("h",I(I(P,Q),R),L("np",N(P),app("h",L("p",P,absurd(Q,app("np","p")))))))
    add("p28","continuation_negation",I(I(I(P,Q),R),I(O(N(P),Q),R)),
        L("h",I(I(P,Q),R),L("u",O(N(P),Q),case("u","np",app("h",L("p",P,absurd(Q,app("np","p")))),"q",app("h",L("p",P,"q"))))))
    add("p29","branching_contradiction",I(O(P,Q),I(A(N(P),N(Q)),R)),
        L("u",O(P,Q),L("h",A(N(P),N(Q)),case("u","p",absurd(R,app(fst("h"),"p")),"q",absurd(R,app(snd("h"),"q"))))))
    add("p30","branching_contradiction",I(I(P,O(Q,R)),I(A(P,N(Q)),R)),
        L("h",I(P,O(Q,R)),L("u",A(P,N(Q)),case(app("h",fst("u")),"q",absurd(R,app(snd("u"),"q")),"r","r"))))
    add("p31","disjunctive_transport",I(I(O(P,Q),R),I(O(P,S),O(R,S))),
        L("h",I(O(P,Q),R),L("u",O(P,S),case("u","p",left(app("h",left("p",Q)),S),"s",right(R,"s")))))
    add("p32","shared_premise",I(A(I(P,Q),I(R,Q)),I(O(P,R),A(Q,Q))),
        L("h",A(I(P,Q),I(R,Q)),L("u",O(P,R),case("u","p",pair(app(fst("h"),"p"),app(fst("h"),"p")),"r",pair(app(snd("h"),"r"),app(snd("h"),"r"))))))
    add("p33","de_morgan_conjunction",I(N(A(P,Q)),I(P,N(Q))),
        L("h",N(A(P,Q)),L("p",P,L("q",Q,app("h",pair("p","q"))))))
    add("p34","de_morgan_conjunction",I(I(P,N(Q)),N(A(P,Q))),
        L("h",I(P,N(Q)),L("u",A(P,Q),app(app("h",fst("u")),snd("u")))))
    add("p35","negative_translation",I(N(N(A(P,Q))),A(N(N(P)),N(N(Q)))),
        L("h",N(N(A(P,Q))),pair(L("np",N(P),app("h",L("u",A(P,Q),app("np",fst("u"))))),L("nq",N(Q),app("h",L("u",A(P,Q),app("nq",snd("u"))))))))
    add("p36","negative_translation",I(A(N(N(P)),N(N(Q))),N(N(A(P,Q)))),
        L("h",A(N(N(P)),N(N(Q))),L("nu",N(A(P,Q)),app(fst("h"),L("p",P,app(snd("h"),L("q",Q,app("nu",pair("p","q")))))))))
    add("p37","negative_translation",I(N(N(I(P,Q))),I(P,N(N(Q)))),
        L("h",N(N(I(P,Q))),L("p",P,L("nq",N(Q),app("h",L("pq",I(P,Q),app("nq",app("pq","p"))))))))
    add("p38","negative_translation",I(I(P,N(N(Q))),N(N(I(P,Q)))),
        L("h",I(P,N(N(Q))),L("npq",N(I(P,Q)),app("npq",L("p",P,absurd(Q,app(app("h","p"),L("q",Q,app("npq",L("p2",P,"q"))))))))))
    add("p39","branching_contradiction",I(I(P,Q),I(N(O(Q,R)),N(O(P,R)))),
        L("pq",I(P,Q),L("nqr",N(O(Q,R)),L("u",O(P,R),case("u","p",app("nqr",left(app("pq","p"),R)),"r",app("nqr",right(Q,"r")))))))
    return rows

def negatives():
    specs=[
        ("n01","branching_invalid",I(A(I(P,Q),I(R,S)),I(O(P,R),A(Q,S)))),
        ("n02","classical_only",I(I(N(Q),N(P)),I(P,Q))),
        ("n03","classical_only",I(N(A(P,Q)),O(N(P),N(Q)))),
        ("n04","classical_only",I(N(N(O(P,Q))),O(N(N(P)),N(N(Q))))),
        ("n05","classical_only",I(I(P,O(Q,R)),O(I(P,Q),I(P,R)))),
        ("n06","classical_only",I(N(N(A(P,Q))),A(P,Q))),
        ("n07","classical_only",I(I(I(A(P,Q),R),A(P,Q)),A(P,Q))),
        ("n08","classical_only",O(I(P,Q),I(Q,P))),
        ("n09","classical_only",I(A(I(N(P),Q),I(N(N(P)),Q)),Q)),
        ("n10","classical_only",I(N(N(I(P,Q))),I(P,Q))),
        ("n11","classical_only",I(I(P,N(Q)),O(N(P),N(Q)))),
        ("n12","classical_only",I(N(N(O(P,N(P)))),O(P,N(P)))),
        ("n13","branching_invalid",I(A(I(P,Q),I(Q,R)),I(R,P))),
        ("n14","branching_invalid",I(I(P,A(Q,R)),I(Q,P))),
        ("n15","branching_invalid",I(O(P,A(Q,R)),A(P,Q))),
        ("n16","branching_invalid",I(A(I(P,Q),N(Q)),P)),
    ]
    return [dict(id=id,family=f,formula=formula,expected=False) for id,f,formula in specs]


def tuple_tree(value):
    return tuple(map(tuple_tree,value)) if isinstance(value,list) else value


def forces(f,world,successors,valuation):
    if isinstance(f,str):return False if f==F else bool(valuation[f]>>world&1)
    op,a,b=f
    if op=="I":return all(not forces(a,w,successors,valuation) or forces(b,w,successors,valuation) for w in successors[world])
    if op=="A":return forces(a,world,successors,valuation) and forces(b,world,successors,valuation)
    if op=="O":return forces(a,world,successors,valuation) or forces(b,world,successors,valuation)
    raise ValueError(op)


def countermodel(formula):
    # Fixed small rooted Kripke frames; no proof ranker or generated train templates.
    frames=[((0,),),((0,1),(1,)),((0,1,2),(1,),(2,)),
            ((0,1,2),(1,2),(2,)),((0,1,2,3),(1,3),(2,3),(3,))]
    for succ in frames:
        allowed=[m for m in range(1<<len(succ)) if all(not (m>>w&1) or all(m>>v&1 for v in ns) for w,ns in enumerate(succ))]
        for vals in itertools.product(allowed,repeat=4):
            env=dict(zip((P,Q,R,S),vals))
            if not forces(formula,0,succ,env):
                return {"successors":succ,"valuation":env,"root":0}
    raise ValueError("no predeclared small Kripke countermodel")


def main():
    rows=positives()+negatives()
    for r in rows:
        if not r["expected"]:
            r["countermodel"]=countermodel(r["formula"])
    out=Path(__file__).with_name("data")/"stem_independent_panel.json"
    out.write_text(json.dumps({"schema":"stem-independent-panel-v1","scope":"explicit independently authored natural deductions and Kripke controls; no current train/search selection","rows":rows},indent=2)+"\n")
    print(len(rows),sum(r["expected"] for r in rows))


if __name__=="__main__":main()
