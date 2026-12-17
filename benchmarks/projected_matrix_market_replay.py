"""Re-score the recorded Matrix Market observations without re-timing."""
import argparse
import json
from pathlib import Path
from statistics import median

from axiom_gtc import ProjectionRouteProfile, select_projection_route


def replay(row):
    profiles=[]
    for route,obs in row['observations'].items():
        setups=[setup for setup,_ in obs]
        calls=[t for _,batch in obs for t in batch]
        profiles.append(ProjectionRouteProfile(route,row['scope'],'cpu',
                      (min(setups),max(setups)),(min(calls)//3,(max(calls)+2)//3)))
    output=[]
    for h in row['holdout']:
        common=dict(expected_calls=h['calls'],minimum_saving_bps=500)
        original=select_projection_route(profiles,**common)
        if original.route!=h['choice']:
            raise RuntimeError('original selector disagrees with archived decision')
        revised=select_projection_route(profiles,default_route='indexed',**common)
        timings={name:median(ns) for name,ns in h['cpu_ns'].items()}
        fastest=min(timings,key=timings.__getitem__)
        selected=revised.route or 'indexed'
        output.append(dict(calls=h['calls'],original=original.route,chosen=revised.route,
                           reason=revised.reason,fastest=fastest,regret=timings[selected]/timings[fastest],
                           ratio_to_indexed=timings[selected]/timings['indexed']))
    return dict(case=row['case'],fixture_sha256=row['fixture_sha256'],holdout=output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,nargs='+')
    args=parser.parse_args()
    for path in args.input:
        for i,line in enumerate(path.read_text().splitlines()):
            row=json.loads(line)
            if i:
                print(json.dumps(dict(process=path.stem,**replay(row)),separators=(',',':')))


if __name__=='__main__':
    main()
