"""Original Kickmix binary export of integrated chart, not full decoder."""
import argparse,json
from pathlib import Path
import kickmix as km
from axiom_gtc.r45_projective import Emitter
from axiom_gtc.r48_integrated_chart import paired_chart
from scripts.benchmark_r46_kickmix_bridge import run,sha

def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 receipt=json.loads(Path('benchmarks/r48/integrated-chart.json').read_text())
 xs=[sum(int(v,16)<<(12*i) for i,v in enumerate(row['syndrome'])) for row in receipt['rows']]
 b=Emitter();r=run(args.out,'r48-integrated-chart',paired_chart(35,b),889,'memo',xs,xs,int(receipt['expected_phase_mask'],16),seed=484682)
 r.update(scope=receipt['scope'],kickmix_sha256=sha(km.__file__),panel_seed=receipt['seed'],panel_attempts=receipt['attempts'],panel_refused=receipt['refused'])
 Path('benchmarks/r48/kickmix-integrated.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
