"""Verify R39 and preserve the historical R38 source snapshots."""
import argparse,hashlib,json,gzip
from pathlib import Path
from verify_r39_frozen_baseline import verify,DEFAULT

def verify_decoder(manifest,path):
    info=json.loads(Path(manifest).read_text())['decoder_artifact']
    p=Path(path);compressed=hashlib.sha256();raw=hashlib.sha256();size=0
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):compressed.update(chunk)
    with gzip.open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):raw.update(chunk);size+=len(chunk)
    if p.stat().st_size!=info['size_bytes'] or size!=info['raw_size_bytes'] or compressed.hexdigest()!=info['gzip_sha256'] or raw.hexdigest()!=info['raw_sha256']:
        raise RuntimeError('decoder byte integrity mismatch')
    return size

def main():
    a=argparse.ArgumentParser();a.add_argument('--gtc',type=Path,default=DEFAULT);a.add_argument('--loop',type=Path,required=True);a.add_argument('--manifest',type=Path,default=DEFAULT/'benchmarks/r40/R39_BENCHMARK.json');a.add_argument('--decoder',type=Path);p=a.parse_args()
    print('Verified R39 immutable source and working paths:',verify(p.manifest,p.gtc,p.loop))
    print('Verified historical R38 immutable source and working paths:',verify(p.gtc/'benchmarks/r39/R38_BENCHMARK.json',p.gtc,p.loop))
    if p.decoder is not None:print('Verified compressed and decompressed R39 decoder bytes:',verify_decoder(p.manifest,p.decoder))
if __name__=='__main__':main()
