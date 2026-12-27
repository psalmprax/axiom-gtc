from pathlib import Path
import json
from benchmark import graph_case,echo_case
from dependent_magic import run
rows=[]
for kind,fn,args in [('graph',graph_case,(64,8,15064,False)),('graph',graph_case,(128,8,15128,False)),('graph',graph_case,(256,8,15256,False)),('dependent',run,(128,6,15759)),('dependent',run,(256,6,15887)),('echo',echo_case,(128,8,15281))]:
    rows.append({'kind':kind,**fn(*args)});Path(__file__).with_name('final-receipt.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
