import runpy,time
from pathlib import Path
p=runpy.run_path(str(Path(__file__).resolve().parents[2]/'tests/test_exact_affine_path_batch_r14.py'))
for k,v in p.items():
    if k.startswith('test_'):
        t=time.monotonic();v();print(k,'PASS',round(time.monotonic()-t,3),flush=True)
