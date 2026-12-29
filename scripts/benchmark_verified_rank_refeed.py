"""Re-run the finite loop and actual 889-wire R45 extraction against R46."""
import argparse, hashlib, json
from pathlib import Path
from random import Random
from axiom_gtc import r45_projective as R
from axiom_gtc.r46_projected_tensor import projected_product84, certify_projection
from axiom_gtc.verified_rank_refeed import refine, projector
from scripts.benchmark_r45_projective import synd
from scripts.benchmark_r46_projected_tensor import run

def identity(terms):
    return hashlib.sha256(json.dumps(terms,separators=(',',':')).encode()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cases',type=int,default=16)
    parser.add_argument('--output',type=Path,default=Path('benchmarks/r45/verified_rank_refeed_receipt.json'))
    args=parser.parse_args()
    if args.cases < 1:
        parser.error('cases must be positive')
    decisions={}
    for d in (2,3,6,12):
        t,receipt=refine(d,hyperplane_cap=2048)
        receipt.update(initial_sha256=identity(receipt['initial_terms']),final_sha256=identity(t))
        decisions[str(d)]=receipt
        print(d,receipt['initial_rank'],receipt['final_rank'],receipt['rounds'],flush=True)
    t=decisions['12']['final_terms']
    projection=projector(t)
    rng=Random(6013); cases=[]; expected=[]; refused=0
    while len(cases)<args.cases:
        err={R.F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),35)}
        S=synd(err,35)
        try:
            out,heads,c,*_=R.direct_error_values(S,False)
        except (ValueError,AssertionError):
            refused+=1;continue
        if out!=err:
            raise AssertionError('reference mismatch')
        cases.append(sum(v<<(12*i) for i,v in enumerate(S)))
        expected.append(sum(v<<(24*i) for i,v in enumerate(heads))|(c<<840))
    baseline=run(cases,expected,6014,projector=projected_product84)
    candidate=run(cases,expected,6014,projector=projection)
    accept=candidate['total']['CCX']<baseline['total']['CCX'] and len(t)<42
    result=dict(baseline_identity='R46 rank-84 runtime-mask projection, e441b61a67efc6b84c7fd6ba86efc340dde27efa',
                context='R39+ 900Q static T-like 317207 complete-decoder control is not the same scope; no decoder promotion.',
                preceding_projector_rank99=99,refinement=decisions,projection_basis_checks=certify_projection(),
                candidate_rank=2*len(t),baseline_rank=84,full_weight_cases=len(cases),refused=refused,
                exact_full_extraction=baseline,candidate_full_extraction=candidate,accepted=accept,
                final_identity=identity(t) if accept else identity(decisions['12']['initial_terms']),
                plateau_criterion='No strict exact rank decrease in complete bounded support search; maximum eight rounds.',
                limitations='Generic full-weight extraction only, not a complete decoder, no official shot or real hardware claim. Rank-one search within incumbent product span; greedy quotient hyperplane basis search is truncated for degree12.')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('baseline',baseline,'candidate',candidate,'accepted',accept,flush=True)

if __name__=='__main__':
    main()
