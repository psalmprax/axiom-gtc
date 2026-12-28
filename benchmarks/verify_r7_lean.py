"""Kernel-check unique exported theorem/term bodies, in bounded chunks.

Identical theorem declarations differing only in names are replayed once.
Reject sorry/admit/axiom and any input line not matching expected export.
"""
import argparse,concurrent.futures,hashlib,json,re,subprocess,tempfile,time
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--lean',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('files',nargs='+',type=Path);a=p.parse_args()
    unique={};files=[]
    for f in a.files:
        lines=f.read_text().splitlines();header=lines[:3]
        assert header==['set_option autoImplicit false','set_option linter.unusedVariables false','set_option warningAsError true']
        count=0
        for line in lines[3:]:
            m=re.fullmatch(r'theorem [A-Za-z0-9_]+ (.+)',line)
            if not m or re.search(r'\b(sorry|admit|axiom)\b',line):raise ValueError("unapproved export syntax")
            body=m.group(1);unique.setdefault(body,len(unique));count+=1
        files.append(dict(file=f.name,directory=f.parent.name,sha256=sha(f),declarations=count))
    items=list(unique)
    start=time.perf_counter();version=subprocess.check_output([a.lean,'--version'],text=True).strip()
    with tempfile.TemporaryDirectory() as td:
        paths=[]
        for i in range(0,len(items),64):
            path=Path(td)/f'Batch{i//64}.lean'
            path.write_text('\n'.join(header+[f'theorem check_{j} {items[j]}' for j in range(i,min(i+64,len(items)))])+'\n')
            paths.append(path)
        def run(path):
            z=subprocess.run([a.lean,'-j','1','-s','65536',str(path)],capture_output=True,text=True,timeout=120)
            return dict(batch=path.name,exit=z.returncode,output=z.stdout+z.stderr)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:receipt=list(ex.map(run,paths))
    bad=[x for x in receipt if x['exit']!=0 or x['output'].strip()]
    data=dict(lean_version=version,files=files,total_declarations=sum(x['declarations'] for x in files),
        unique_declaration_bodies=len(unique),batches=len(receipt),passed=len(receipt)-len(bad),
        seconds=time.perf_counter()-start,failures=bad)
    a.out.write_text(json.dumps(data,indent=2)+'\n');print({k:v for k,v in data.items() if k not in ('files','failures')},flush=True)
    if bad:raise SystemExit(1)
if __name__=='__main__':main()
