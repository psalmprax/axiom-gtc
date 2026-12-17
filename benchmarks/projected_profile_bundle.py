"""Compare fresh calibration and file-backed profile reuse in new processes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import process_time_ns

from axiom_gtc import (
    NativeEngine, coordinate_projection_profile_scope, decode_projection_profiles,
    encode_projection_profiles, select_projection_route,
)
from projected_calibration_cost import CALIBRATIONS, calibrate
from projected_route_selection import MARGIN_BPS, ROUTES, fixtures
from projected_sparse_plan import exact_oracle, indexed_pushdown, prepared, tensor

CALLS = (1,8,32,96)
LIGHT = CALIBRATIONS[1]


def digest(item):
    return sha256(repr(item).encode()).hexdigest()


def context(native):
    root=Path(__file__).resolve().parents[1]
    sources=(root/'src/axiom_gtc/projection_selection.py',
             root/'src/axiom_gtc/coordinate_sparse_plan.py',
             root/'src/axiom_gtc/projection_profile_bundle.py',
             Path(__file__).resolve(),
             root/'benchmarks/projected_calibration_cost.py',
             root/'benchmarks/projected_sparse_plan.py')
    build=digest(tuple(sha256(p.read_bytes()).hexdigest() for p in (*sources,native)))
    cpuinfo=Path('/proc/cpuinfo')
    model=next((x for x in cpuinfo.read_text().splitlines() if x.startswith('model name')),'') if cpuinfo.is_file() else ''
    environment=digest((platform.platform(),platform.machine(),platform.python_version(),model))
    return build,environment


def example(engine, case, domain, build, environment, args):
    name, ash,bsh,a_slots,b_slots,query,frames=case
    builders={'indexed':indexed_pushdown,
              'packed_python':lambda c:prepared(c,True,direct=True),
              'packed_native':lambda c:prepared(c,True,engine,direct=True)}
    start=process_time_ns()
    a,b=tensor(ash,a_slots,(1,)*len(a_slots)),tensor(bsh,b_slots,(1,)*len(b_slots))
    scope=coordinate_projection_profile_scope(
        a,b,(1,),(0,),query,implementation_sha256=build,environment_sha256=environment,
        assumptions_sha256=digest(('exact selected tuple, checked scope',domain,LIGHT,ROUTES,
                                    'same bounded work/byte caps',digest(frames[:6]))))
    scope_ns=process_time_ns()-start
    path=args.directory/(name+'.json')
    if args.mode=='calibrate':
        expected=[exact_oracle(case,*f) for f in frames[:6]]
        rows,_,_=calibrate(case,expected,scope,builders,LIGHT)
    else:
        rows=decode_projection_profiles(path.read_bytes(),expected_scope=scope,expected_clock='cpu')
    chosen=[select_projection_route(rows,expected_calls=n,minimum_saving_bps=MARGIN_BPS).route for n in CALLS]
    total_ns=process_time_ns()-start
    bundle=encode_projection_profiles(rows)
    if args.mode=='calibrate':
        path.write_bytes(bundle)
    return dict(case=name,scope=scope,mode=args.mode,bundle_bytes=len(bundle),
                bundle_sha256=sha256(bundle).hexdigest(),scope_ns=scope_ns,
                total_ns=total_ns,choices=chosen)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path('build/native/libaxiom_gtc_native.so'))
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--mode',choices=('calibrate','reuse'),required=True)
    args=parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    engine=NativeEngine(args.native)
    metadata=context(args.native)
    print(json.dumps(dict(mode=args.mode,calls=CALLS,build=metadata[0],environment=metadata[1],
                          python=platform.python_version(),machine=platform.machine())))
    for case,domain in fixtures():
        print(json.dumps(example(engine,case,domain,*metadata,args),separators=(',',':')))


if __name__=='__main__':
    main()
