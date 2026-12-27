"""Reproduce exact virtual-frame CLI fixtures and matched component readout.

Run from repository root with PYTHONPATH=src. Wall timing includes Python
startup, circuit execution, query and sample generation, JSON result writing.
No external packages, all structured circuits with explicit output budget.
"""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    examples=ROOT/'examples/exact_frame';rows=[];components=[]
    source=ROOT/'src/axiom_gtc/exact_frame_simulator.py';cs=ROOT/'src/axiom_gtc/exact_component_readout.py'
    for f in sorted(examples.glob('*.json')):
        if '-components-' in f.stem:continue
        p=out/(f.stem+'.result.json');t=time.perf_counter()
        subprocess.run([sys.executable,'-m','axiom_gtc.exact_frame_simulator',str(f),'--output',str(p)],check=True)
        sec=time.perf_counter()-t;r=json.loads(p.read_text());n=r['n'];samples=r['samples']
        if f.stem.startswith('ghz'):
            valid=all(v in (0,(1<<n)-1) for v in samples)
        elif f.stem.startswith('phase-bell'):
            valid=all(v>>(n//2)==v&((1<<(n//2))-1) for v in samples)
        else:valid=all(0<=v<1<<n for v in samples)
        if not valid:raise AssertionError('sample support')
        exp=1 if f.stem.startswith('ghz') else n//2 if f.stem.startswith('phase-bell') else n
        if r['basis_probabilities'][0]['value']!={'coeffs':[1,0,0,0],'exp':exp}:raise AssertionError('exact probability')
        rows.append({'example':f.name,'qubits':n,'result':p.name,'input_sha256':sha(f),'result_sha256':sha(p),'cli_wall_seconds':sec,
                     'shots':len(samples),'valid_support_or_parity':valid,'first_bit_zero_shots':sum(v&1==0 for v in samples),'distinct':len(set(samples)),
                     'metrics':r['metrics'],'exact_p0':r['basis_probabilities'][0]['value'],'exact_first_observable':r['pauli_expectations'][0]['value']})
    for n in (64,128):
        f=examples/f'phase-bell-components-{n}.json'
        oldf=examples/f'phase-bell-{n}.json';oldp=out/f'phase-bell-{n}.result.json';old=json.loads(oldp.read_text())
        spec=json.loads(f.read_text());source_spec=json.loads(oldf.read_text());spec['backend']=source_spec['backend']
        if spec!=source_spec:raise AssertionError('matched input changed')
        p=out/(f.stem+'.result.json');t=time.perf_counter()
        subprocess.run([sys.executable,'-m','axiom_gtc.exact_component_readout',str(f),'--output',str(p)],check=True)
        sec=time.perf_counter()-t;r=json.loads(p.read_text());samples=r['samples']
        valid=all(v>>(n//2)==v&((1<<(n//2))-1) for v in samples)
        if not valid or len(samples)!=len(old['samples']) or r['basis_probabilities']!=old['basis_probabilities'] or r['pauli_expectations']!=old['pauli_expectations']:
            raise AssertionError('component matched output')
        earlier=next(x for x in rows if x['example']==oldf.name)
        components.append({'example':f.name,'qubits':n,'input_sha256':sha(f),'result_sha256':sha(p),
              'baseline_input_sha256':earlier['input_sha256'],'baseline_result_sha256':earlier['result_sha256'],'baseline_cli_wall_seconds':earlier['cli_wall_seconds'],
              'component_cli_wall_seconds':sec,'ratio':earlier['cli_wall_seconds']/sec,'shots':len(samples),'valid_pair_parity':valid,
              'first_bit_zero_shots':sum(v&1==0 for v in samples),'exact_probabilities_and_paulis_equal':True,'readout':r['readout']})
    (out/'cli-receipt.json').write_text(json.dumps({'source_sha256':sha(source),'scope':'local one-shot CLI timing including Python process, exact simulation, queries, random seeded samples and JSON output; not benchmark of hardware or distribution proof','rows':rows},indent=2)+'\n')
    (out/'component-cli-receipt.json').write_text(json.dumps({'source_sha256':sha(cs),'baseline_source_sha256':sha(source),'scope':'same 64 shots, seed, circuit and exact query list through CLI; backend changed only, single wall timing incl startup/JSON, not claims about general device timing; different randomized sample sequence is permitted','rows':components},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
