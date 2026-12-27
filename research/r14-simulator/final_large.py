from pathlib import Path
import json
from benchmark import base_case
rows=[]
for n,identity,sparse in [(64,False,False),(128,True,False),(256,False,True)]:
    rows.append(base_case(n,identity,sparse));Path(__file__).with_name('final-large-receipt.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
