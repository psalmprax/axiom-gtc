"""Exact basis query interface for R15 and legacy fallback."""
import argparse,json
from .quadratic_magic_portfolio import basis_query_portfolio

def run(d):
    indices=d['indices'];v,r=basis_query_portfolio(d['qubits'],d['circuit'],indices,d.get('initial',0),max_table_entries=d.get('max_table_entries',65536),max_live_entries=d.get('max_live_entries',262144),max_work=d.get('max_work',20_000_000),max_magic_rank=d.get('max_magic_rank',16),max_inert=d.get('max_inert',2048));return {'route':r,'outputs':[{'index':i,'amplitude':a.json(),'probability':(a*a.conjugate()).json()} for i,a in zip(indices,v)]}

def main():
    p=argparse.ArgumentParser(description='Exact rank-reduced magic and quadratic Gauss compiler');p.add_argument('document');a=p.parse_args()
    try:
        with open(a.document) as f:d=json.load(f)
        print(json.dumps(run(d),indent=2,allow_nan=False));return 0
    except (ValueError,TypeError,KeyError,OverflowError) as e:print(json.dumps({'status':'refused','reason':str(e)}));return 2
if __name__=='__main__':raise SystemExit(main())
