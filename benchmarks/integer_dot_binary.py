"""Exact binary dot vs general AXIOM/GMP and FLINT, including packing."""
import argparse
import ctypes as C
from hashlib import sha256
import json
from operator import mul
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import flint

from axiom_gtc import NativeEngine, integer_dot, prepare_binary_dot_operand
from integer_dot_capacity import BITS, LENGTHS, vectors

REPEATS = 9


def probe_function(path):
    if path is None:
        return None
    lib = C.CDLL(str(path.resolve(strict=True)))
    fn = lib.probe_decimal_mpz_dot
    strings = C.POINTER(C.c_char_p)
    fn.argtypes = [strings,strings,C.c_size_t,C.c_void_p,C.c_size_t]
    fn.restype = C.c_int
    return fn


def run_case(engine, portable, probe, length, bits):
    a,b = vectors(length,bits)
    expected = sum(map(mul,a,b))
    def pack():
        return (prepare_binary_dot_operand(a),prepare_binary_dot_operand(b))
    def decimal():
        encoder = engine._inputs()
        return (encoder.array(a,length),encoder.array(b,length))
    def flint_input():
        return (flint.fmpz_mat(1,length,a),flint.fmpz_mat(length,1,b))

    pa,pb = pack()
    da,db = decimal()
    fa,fb = flint_input()
    dims,axis = (C.c_size_t*1)(length),(C.c_size_t*1)(0)

    def gmp_tensor_preencoded():
        rows = engine._result(engine._lib.gtc_contract,dims,1,da,length,
                              dims,1,db,length,axis,axis,1,length)
        return int(rows[0])

    def gmp_dot_probe():
        out = C.create_string_buffer(1240)
        if probe(da,db,length,out,len(out)):
            raise RuntimeError('diagnostic GMP decimal probe rejected input')
        return int(out.value)

    valid_bound = (length * max(map(abs,a)) * max(map(abs,b))).bit_length()<=4096
    arms = {'flint_one_shot':lambda:int(mul(*flint_input())[0,0]),
            'flint_reused':lambda:int((fa*fb)[0,0]),'python':lambda:sum(map(mul,a,b)),
            'binary_pack':pack,'decimal_pack':decimal,'flint_pack':flint_input}
    if valid_bound:
        arms.update({'axiom_direct':lambda:integer_dot(engine,a,b,domain='direct')[0],
                     'axiom_tensor_preencoded':gmp_tensor_preencoded,
                     'binary_one_shot':lambda:engine.dot_binary(*pack()),
                     'binary_reused':lambda:engine.dot_binary(pa,pb)})
        if probe is not None:
            arms['decimal_fused_preencoded_diagnostic'] = gmp_dot_probe
        if portable is not None:
            arms['portable_binary_reused'] = lambda:portable.dot_binary(pa,pb)
    else:
        for call in (lambda:integer_dot(engine,a,b,domain='direct'),lambda:engine.dot_binary(pa,pb)):
            try:
                call()
            except ValueError:
                continue
            raise RuntimeError('expected deterministic coefficient-bound rejection')
    times = {key:[] for key in arms}
    names = tuple(arms)
    for count in range(REPEATS+1):
        for key in names[count%len(names):]+names[:count%len(names)]:
            t0 = perf_counter_ns()
            v = arms[key]()
            delta = perf_counter_ns()-t0
            if key.endswith('_pack'):
                if len(v)!=2:
                    raise RuntimeError('packing result shape differs')
            elif v!=expected:
                raise RuntimeError(f'{key}: exact dot differs')
            if count:
                times[key].append(delta)
            del v
    return dict(length=length,bits=bits,accepted=valid_bound,
                input_sha256=sha256(repr((a,b)).encode()).hexdigest(),
                result_sha256=sha256(str(expected).encode()).hexdigest(),
                packed_bytes=pa.packed_payload_bytes+pb.packed_payload_bytes,
                decimal_token_bytes=sum(len(str(v))+1 for v in a+b),
                methods={name:dict(samples_ns=v,median_ns=median(v)) for name,v in times.items()})


def memory_sample(engine, kind, length, bits, arm):
    # Fresh process per case/arm. Trace only the path and its allocations;
    # ru_maxrss includes common Python, imported libraries and source data.
    import resource
    import sys
    import tracemalloc
    a,b = vectors(int(length),int(bits))
    expected = sum(map(mul,a,b))
    if kind == 'trace':
        tracemalloc.start()
    if arm == 'direct':
        fn = lambda:integer_dot(engine,a,b,domain='direct')[0]
    elif arm == 'binary_one_shot':
        fn = lambda:engine.dot_binary(prepare_binary_dot_operand(a),prepare_binary_dot_operand(b))
    elif arm == 'flint':
        fn = lambda:int((flint.fmpz_mat(1,len(a),a)*flint.fmpz_mat(len(b),1,b))[0,0])
    else:
        raise ValueError('unknown memory benchmark arm')
    for _ in range(5):
        if fn()!=expected:
            raise RuntimeError('memory measurement disagrees with exact dot oracle')
    if kind == 'trace':
        _, peak = tracemalloc.get_traced_memory()
        stats = dict(python_peak_traced_bytes=peak)
    else:
        scale = 1 if sys.platform == 'darwin' else 1024
        stats = dict(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*scale)
    return dict(length=int(length),bits=int(bits),method=arm,**stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=Path('build/native/libaxiom_gtc_native.so'))
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--portable', type=Path)
    parser.add_argument('--memory', nargs=4, metavar=('MODE','LENGTH','BITS','METHOD'))
    args = parser.parse_args()
    engine = NativeEngine(args.native)
    if args.memory:
        print(json.dumps(memory_sample(engine,*args.memory)))
        return
    probe = probe_function(args.probe)
    portable = NativeEngine(args.portable) if args.portable else None
    print(json.dumps(dict(repeats=REPEATS,python=platform.python_version(), machine=platform.machine(),
                          flint=flint.__version__, libflint=str(flint.__FLINT_VERSION__),
                          probe=probe is not None, portable=portable is not None),separators=(',',':')))
    for length in LENGTHS:
        for bits in BITS:
            print(json.dumps(run_case(engine,portable,probe,length,bits),separators=(',',':')))


if __name__ == '__main__':
    main()
