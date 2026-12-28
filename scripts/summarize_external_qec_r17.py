"""Summarize receipts without pooling protocols or changing raw evidence."""
from pathlib import Path
import math,json
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r17-external-qec'

def wilson(f,n):
    if not n:return None
    p=f/n;z=1.959963984540054;q=1+z*z/n
    v=(p+z*z/(2*n))/q;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/q
    return [v-w,v+w]

def combine(paths):
    rows=[];receipts=[]
    for f in paths:
        d=json.loads(f.read_text());rows.extend(d['stochastic']);receipts.append(d)
    cycles=sum(x['trials']*x['cycles'] for x in rows)
    n=sum(x['trials'] for x in rows);f=sum(x['metrics']['final_failures'] for x in rows)
    if any(len(x['stochastic'])!=8 for x in receipts):raise ValueError("incomplete adaptive receipt")
    return {'wire_budget':receipts[0]['evidence']['peak_configured_wire_count'],'shots':n,'strict_block_failures':f,
            'strict_fraction':f/n,'descriptive_wilson_95':wilson(f,n),
            'mean_cnot_cycle':sum(x['metrics']['cnot'] for x in rows)/cycles,'mean_ticks_cycle':sum(x['metrics']['ticks'] for x in rows)/cycles,
            'zero_syndrome_logical_failure':sum(x['metrics'].get('zero_syndrome_logical_failure',0) for x in rows),
            'separate_cycles':{str(c):{'shots':sum(x['trials'] for x in rows if x['cycles']==c),'failures':sum(x['metrics']['final_failures'] for x in rows if x['cycles']==c)} for c in (3,8)}}

def main():
    grouped=defaultdict(list)
    for p in list(ROOT.glob('*.json'))+list((ROOT/'replay').glob('*.json')):
        d=json.loads(p.read_text())
        if isinstance(d,dict) and d.get('schema')=='axiom.r17.adaptive-comparison/v1':grouped[d['arm']].append(p)
    out={'adaptive':{a:combine(paths) for a,paths in sorted(grouped.items())},'bp_osd_noisy_terminal':[]}
    if (ROOT/'bp-bounded-prefixes.json').exists():out['bp_bounded_diagnostic_prefixes']=json.loads((ROOT/'bp-bounded-prefixes.json').read_text())
    for path in sorted((ROOT/'bp').glob('*.json')):
        d=json.loads(path.read_text());n=d['shots_per_basis'];k=d['resources']['k']
        out['bp_osd_noisy_terminal'].append({'arm':d['arm'],'rate':d['rate'],'rounds':d['rounds'],'shots_per_basis':n,
            'resources':d['resources'],'per_basis':{a:{'block_failures':v['block_failures'],'block_fraction':v['block_failures']/n,
                'wilson_95':wilson(v['block_failures'],n),'logical_bit_failures':v['logical_bit_failures'],'logical_bit_fraction':v['logical_bit_failures']/(n*k),
                'syndrome_mismatch':v.get('syndrome_mismatch',0)} for a,v in d['counts'].items()}})
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
