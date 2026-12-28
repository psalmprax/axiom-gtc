"""Re-evaluate near-score ties through the original Torch scorer.

This is an empirical rank/proof trace admission, not a universal bound on
floating-point error; defaults stay unchanged.
"""
import argparse,json
from pathlib import Path
import torch
import stem_phase_geometry_native_r7 as n
import stem_phase_geometry_portfolio_r7 as p

def main():
    a=argparse.ArgumentParser();a.add_argument('--listwise',required=True,type=Path);a.add_argument('--panels',required=True,nargs='+',type=Path);a.add_argument('--out',required=True,type=Path);v=a.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    li=json.loads((v.listwise/'research-receipt.json').read_text())
    rows=[]
    for panel in v.panels:
        data=p.rows_from(panel)
        for arm in ('phase','classical'):
            m=p.load_model(*li['selected'][arm],v.listwise,listwise=True)
            z=n.real_replay(data,m,True);z.update(panel=panel.name,arm=arm,targets=len(data),threshold=1e-5)
            rows.append(z);print(panel.name,arm,z['exact_trace'],z['speedup'],z['check'],flush=True)
    v.out.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
