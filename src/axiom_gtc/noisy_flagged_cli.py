"""Run actual conditional flagged extraction on a compact encoded state."""
import argparse,gzip,json
from pathlib import Path
from .noisy_flagged_css import AdaptiveFlagCircuit,flagged_trajectory


def main():
    p=argparse.ArgumentParser(description='Modeled noisy adaptive flagged CSS extraction')
    p.add_argument('--schedule',required=True,type=Path);p.add_argument('--cycles',type=int,default=3)
    p.add_argument('--seed',type=int,default=91037);p.add_argument('--profile',choices=('ideal','correlated'),default='correlated')
    p.add_argument('--output',type=Path);args=p.parse_args()
    raw=args.schedule.read_bytes()
    if args.schedule.suffix=='.gz':raw=gzip.decompress(raw)
    c=AdaptiveFlagCircuit(json.loads(raw))
    profile={} if args.profile=='ideal' else {'cnot':2e-5,'idle':2e-6,'prep':5e-6,'readout':5e-6,
        'correlated_idle':1e-6,'recovery':1e-4,'logical':2e-5}
    controls=[(i,('X' if i%2==0 else 'Z',i%c.code.k)) for i in range(args.cycles)]
    result={'schema':'axiom.flagged-css64.trajectory/v1','schedule_sha256':c.schedule_sha256,'profile':profile,
        'ideal_certificate':c.certificate,'base_location_counts':c.base.counts,'follow_location_counts':c.follow.counts,
        'semantics':'modeled Pauli noise, actual adaptive physical Clifford schedule, ideal logical preparation and physical logical Pauli controls/recovery; no terminal oracle',
        'trajectory':flagged_trajectory(c,cycles=args.cycles,seed=args.seed,profile=profile,controls=controls,
                                      probe_words=[0,c.code.lx[0]])}
    out=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(out)
    else:print(out,end='')


if __name__=='__main__':main()
