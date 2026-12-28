"""Aggregate completed and explicitly bounded development/holdout panels."""
import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry'
def wilson(f,n):
    if not n:return None
    p=f/n;z=1.959963984540054;q=1+z*z/n
    v=(p+z*z/(2*n))/q;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/q
    return [v-w,v+w]
def main():
    out={'memory':[], 'adaptive':[]}
    for path in sorted(ROOT.rglob('*.json')):
        d=json.loads(path.read_text())
        if not isinstance(d,dict):continue
        if d.get('schema')=='axiom.r18.correlated-memory/v1':
            n=d['shots_per_basis'];status='complete' if n==d['planned_shots_per_basis'] else 'bounded_prefix'
            row={'file':str(path.relative_to(ROOT)),'arm':d['arm'],'rate':d['rate'],'schedule_seed':d['schedule_seed'],'seed':d['seed'],'status':status,'basis_specific_shots':2*n,'planned':2*d['planned_shots_per_basis'],
                 'resources':d['resources'],'modes':{},'paired':d['paired']}
            for m,vs in d['counts'].items():
                f=sum(v['block_failures'] for v in vs.values())
                row['modes'][m]={'block_failures':f,'fraction':f/(2*n),'descriptive_wilson_95':wilson(f,2*n),'logical_bit_failures':sum(v['logical_bit_failures'] for v in vs.values()),'decode_seconds':d['decode_seconds'][m]}
            out['memory'].append(row)
        elif d.get('schema')=='axiom.r18.adaptive/v1':
            rows=d['rows'];n=sum(x['trials'] for x in rows);c=sum(x['trials']*x['cycles'] for x in rows);f=sum(x['metrics']['final_failures'] for x in rows)
            out['adaptive'].append({'file':path.name,'arm':d['arm'],'schedule_seed':d['schedule_seed'],'shots':n,'strict_failures':f,'wilson_95':wilson(f,n),'mean_cnot':sum(x['metrics']['cnot'] for x in rows)/c,'mean_ticks':sum(x['metrics']['ticks'] for x in rows)/c,
                'zero_syndrome_logical_failure':sum(x['metrics'].get('zero_syndrome_logical_failure',0) for x in rows),'strata':len(rows)})
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
