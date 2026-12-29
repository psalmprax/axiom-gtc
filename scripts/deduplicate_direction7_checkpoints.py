"""Consolidate exact duplicate checkpoint bytes, preserving receipt replay."""
import argparse,gzip,hashlib,json
from pathlib import Path
def main():
    q=argparse.ArgumentParser();q.add_argument('folder',type=Path);a=q.parse_args();d=a.folder
    canonical={};aliases={}
    for f in sorted(d.glob('*.npz')):
        h=hashlib.sha256(f.read_bytes()).hexdigest()
        if h in canonical:aliases[f.name]=canonical[h].name
        else:canonical[h]=f
    for p in sorted(d.glob('receipt-*.json.gz')):
        r=json.loads(gzip.decompress(p.read_bytes()));changed=False
        for panel in r['panels']:
            for group in panel['designs']:
                for arm in group['arms']:
                    old=arm['weights_file']
                    if old in aliases:
                        arm['duplicate_weights_original_file']=old;arm['weights_file']=aliases[old];changed=True
        if changed:p.write_bytes(gzip.compress(json.dumps(r,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    for f in aliases:(d/f).unlink()
    print('retained',len(canonical),'unique NPZ checkpoint bytes; aliases',aliases)
if __name__=='__main__':main()
