"""Reassemble split gzip JSON receipts exactly; no model training."""
import argparse,gzip,hashlib,json
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
    raw=d/'research-receipt.json.gz'
    if raw.exists():data=gzip.decompress(raw.read_bytes())
    else:
        meta=json.loads(gzip.decompress((d/'receipt-meta.json.gz').read_bytes()))
        for cap in meta['results']:
            meta['results'][cap]=json.loads(gzip.decompress((d/f'receipt-cap-{cap}.json.gz').read_bytes()))
        data=(json.dumps(meta,indent=2)+'\n').encode()
    expected=(d/'research-receipt.sha256').read_text().split()[0]
    if sha(data)!=expected:raise ValueError("receipt digest mismatch")
    (d/'research-receipt.json').write_bytes(data)
    proof=gzip.decompress((d/'proofs.lean.gz').read_bytes())
    expected=(d/'proofs.sha256').read_text().split()[0]
    if sha(proof)!=expected:raise ValueError('proof digest mismatch')
    (d/'proofs.lean').write_bytes(proof)
    print(d,'verified')
if __name__=='__main__':main()
