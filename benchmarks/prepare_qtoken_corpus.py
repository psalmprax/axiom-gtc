"""Verify/normalize a local Gutenberg Alice source; no implicit network download."""
import argparse
import gzip
import hashlib
from pathlib import Path
import re

RAW='01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e'
NORMALIZED='d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0'
GZIP='ab11b95e6c0150df76bad018f6f6593c6f361a2b0a72f04778403d2c7d736eed'

def sha(data):return hashlib.sha256(data).hexdigest()

def normalize(raw):
    if sha(raw)!=RAW:raise ValueError('raw source differs from pinned Gutenberg edition')
    t=raw.decode('utf-8-sig');s=t.index('*** START OF THE PROJECT GUTENBERG EBOOK');e=t.index('*** END OF THE PROJECT GUTENBERG EBOOK')
    body=t[t.index('\n',s)+1:e];body=re.sub(r'\[Illustration[^\]]*\]',' ',body,flags=re.I)
    text=re.sub('[^a-z]+',' ',body.lower()).strip().encode('ascii')
    if sha(text)!=NORMALIZED:raise ValueError('normalized corpus differs from pinned text')
    return text

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();text=normalize(a.raw.read_bytes());blob=gzip.compress(text,compresslevel=9,mtime=0)
    if sha(blob)!=GZIP:raise ValueError('gzip binary differs from pinned Python/zlib build; normalized bytes match')
    if a.out:
        with a.out.open('xb') as f:f.write(blob)
    print(len(text),sha(text),len(blob),sha(blob))
