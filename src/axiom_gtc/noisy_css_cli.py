"""Run a bounded observed-only protected-state trajectory from JSON receipts."""
import argparse,gzip,json
from pathlib import Path
from .noisy_css_trajectory import ExtractionCircuit,ObservedDecoder,trajectory,logical_probe_state


def _load(path):
    raw=Path(path).read_bytes()
    if str(path).endswith('.gz'):raw=gzip.decompress(raw)
    return json.loads(raw)


def main():
    p=argparse.ArgumentParser(description='Modeled noisy CSS extraction and actual compact encoded-state recovery')
    p.add_argument('--circuit',required=True,type=Path);p.add_argument('--decoder',required=True,type=Path)
    p.add_argument('--cycles',type=int,default=3);p.add_argument('--seed',type=int,default=91037)
    p.add_argument('--profile',choices=('ideal','correlated'),default='correlated')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    c=ExtractionCircuit(_load(args.circuit));d=ObservedDecoder(c,_load(args.decoder))
    profile={} if args.profile=='ideal' else {'cnot':2e-5,'idle':2e-6,'prep':5e-6,'readout':5e-6,
        'correlated_idle':1e-6,'recovery':1e-4,'logical':2e-5}
    controls=[(i,('X' if i%2==0 else 'Z',i%c.code.k)) for i in range(args.cycles)]
    result={'schema':'axiom.css64.noisy-trajectory/v1','circuit_sha256':c.circuit_sha256,'profile':profile,
        'semantics':'stochastic Pauli noise on ideal scheduled Clifford extraction; ideal logical preparation; physical Pauli controls and recovery; decoder receives observed history only',
        'location_counts':c.counts,'trajectory':trajectory(c,d,cycles=args.cycles,seed=args.seed,profile=profile,
            controls=controls,initial_state=logical_probe_state(c.code.k),probe_words=[0,c.code.lx[0]])}
    out=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(out)
    else:print(out,end='')


if __name__=='__main__':main()
