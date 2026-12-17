"""Measure one-sided reuse and mixed-width risks for the binary dot route."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

import flint

from axiom_gtc import NativeEngine, prepare_binary_dot_operand

SEED = 53147931
LENGTH = 2048
FRAMES = 12
TRIALS = 7
FAMILIES = ('balanced-1024', 'asymmetric-31-1900', 'mixed-heavy-tail', 'sparse-wide')


def fixtures():
    rng = Random(SEED)
    def value(bits):
        mag = (1 << (bits-1)) | rng.getrandbits(bits-1)
        return -mag if rng.getrandbits(1) else mag

    for family in FAMILIES:
        def make(right):
            wide = set(rng.sample(range(LENGTH),max(1,LENGTH//100)))
            if family == 'balanced-1024':
                return tuple(value(1024) for _ in range(LENGTH))
            if family == 'asymmetric-31-1900':
                return tuple(value(1900 if right else 31) for _ in range(LENGTH))
            if family == 'mixed-heavy-tail':
                return tuple(value(1900 if i in wide else 17) for i in range(LENGTH))
            return tuple(value(1900) if i in wide else 0 for i in range(LENGTH))
        yield family, tuple(make(False) for _ in range(FRAMES)), make(True)


def measure(engine, family, lefts, right):
    expected = [sum(a*b for a,b in zip(ls,right,strict=True)) for ls in lefts]
    stages = {'binary':prepare_binary_dot_operand, 'flint':lambda values:flint.fmpz_mat(len(values),1,values)}
    cache, prep = {}, {tag:[] for tag in stages}
    for i in range(TRIALS):
        for tag in (('binary','flint') if i%2 else ('flint','binary')):
            start = perf_counter_ns()
            cache[tag] = stages[tag](right)
            prep[tag].append(perf_counter_ns()-start)
    pb,fb = cache['binary'],cache['flint']
    # Prepared controls: both sides resident from outside the timed section.
    pleft = tuple(map(prepare_binary_dot_operand,lefts))
    fleft = tuple(flint.fmpz_mat(1,len(a),a) for a in lefts)
    arms = {'binary_right':lambda i:engine.dot_binary(prepare_binary_dot_operand(lefts[i]),pb),
            'flint_right':lambda i:int((flint.fmpz_mat(1,len(lefts[i]),lefts[i])*fb)[0,0]),
            'binary_both':lambda i:engine.dot_binary(pleft[i],pb),
            'flint_both':lambda i:int((fleft[i]*fb)[0,0]),
            'python':lambda i:sum(a*b for a,b in zip(lefts[i],right,strict=True))}
    times = {key:[] for key in arms}
    names = tuple(arms)
    for i in range(TRIALS+1):
        for key in names[i%len(names):]+names[:i%len(names)]:
            start = perf_counter_ns()
            got = [arms[key](j) for j in range(len(lefts))]
            elapsed = perf_counter_ns()-start
            if got!=expected:
                raise RuntimeError(f'{family}/{key} exact result mismatch')
            if i:
                times[key].append(elapsed)
    tokens = sum(len(str(v))+1 for v in right)
    return dict(case=family, length=len(right), frames=len(lefts),
                input_sha256=sha256(repr((lefts,right)).encode()).hexdigest(),
                right_packed_bytes=pb.packed_payload_bytes, right_decimal_token_bytes=tokens,
                setup_samples_ns=prep,
                methods={key:dict(samples_ns=v,median_batch_ns=median(v)) for key,v in times.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=Path('build/native/libaxiom_gtc_native.so'))
    args = parser.parse_args()
    engine=NativeEngine(args.native)
    print(json.dumps(dict(seed=SEED, trials=TRIALS, python=platform.python_version(),
                          machine=platform.machine(), flint=flint.__version__,
                          libflint=str(flint.__FLINT_VERSION__)),separators=(',',':')))
    for name,lefts,right in fixtures():
        print(json.dumps(measure(engine,name,lefts,right),separators=(',',':')))


if __name__ == '__main__':
    main()
