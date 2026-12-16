"""Paired exact comparison against the original compact preparation code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns
from types import ModuleType

import flint

from axiom_gtc import CompactDotOperand, NativeEngine, prepare_compact_dot_operand
from integer_dot_binary_reuse import fixtures, TRIALS, SEED

BASELINE_SHA256='6bd75f98592abb7d04bd75e42f158c896d58c0308f11d2bb4a9d4ac658f90cbd'


def load_baseline(path):
    code=path.read_bytes()
    if sha256(code).hexdigest()!=BASELINE_SHA256:
        raise ValueError('baseline must match the pinned original binary_dot.py')
    module=ModuleType('axiom_gtc._compact_packing_baseline')
    sys.modules[module.__name__]=module
    exec(compile(code,str(path),'exec'),module.__dict__)
    # Preserve the old algorithm but share the same validated return type/ABI.
    module.CompactDotOperand=CompactDotOperand
    return module.prepare_compact_dot_operand


def run_case(engine, old, family, lefts, right):
    rhs=prepare_compact_dot_operand(right)
    f_rhs=flint.fmpz_mat(len(right),1,right)
    oracle=[sum(x*y for x,y in zip(a,right,strict=True)) for a in lefts]
    packed=[old(a) for a in lefts]
    sample={
        'old_pack':lambda:[old(a) for a in lefts],
        'stream_pack':lambda:[prepare_compact_dot_operand(a) for a in lefts],
        'old_rhs':lambda:[engine.dot_compact(old(a),rhs) for a in lefts],
        'stream_rhs':lambda:[engine.dot_compact(prepare_compact_dot_operand(a),rhs) for a in lefts],
        'flint_rhs':lambda:[int((flint.fmpz_mat(1,len(a),a)*f_rhs)[0,0]) for a in lefts],
    }
    names=tuple(sample)
    samples={name:[] for name in names}
    for t in range(TRIALS+1):
        for name in names[t%len(names):]+names[:t%len(names)]:
            start=perf_counter_ns()
            result=sample[name]()
            elapsed=perf_counter_ns()-start
            if result!=(packed if name.endswith('_pack') else oracle):
                raise RuntimeError(f'{family}, {name}: changed bytes or exact outputs')
            if t:
                samples[name].append(elapsed)
            del result
    return dict(case=family,fixture_sha256=sha256(repr((lefts,right)).encode()).hexdigest(),
                frames=len(lefts),methods={k:dict(samples_ns=v,median_ns=median(v)) for k,v in samples.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path('build/native/libaxiom_gtc_native.so'))
    parser.add_argument('--baseline',type=Path,required=True)
    args=parser.parse_args()
    engine=NativeEngine(args.native)
    old=load_baseline(args.baseline)
    print(json.dumps(dict(seed=SEED,trials=TRIALS,baseline_sha256=BASELINE_SHA256,
                          python=platform.python_version(),machine=platform.machine(),
                          flint=flint.__version__,libflint=str(flint.__FLINT_VERSION__))))
    for family,lefts,right in fixtures():
        print(json.dumps(run_case(engine,old,family,lefts,right),separators=(',',':')))


if __name__=='__main__':
    main()
