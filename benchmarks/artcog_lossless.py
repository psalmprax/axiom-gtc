"""Research-only lossless BF16 word codec; no inference backend is modified."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
import struct
import zlib
import numpy as np

BLOCK = 4096
MAX_WORDS = 1 << 29
MAGIC = b"ABF1"

def _words(a):
    a = np.asarray(a)
    if a.dtype.kind != "u" or a.dtype.itemsize != 2:
        raise ValueError("expected uint16 words, not floating-point weights")
    return np.ascontiguousarray(a, dtype="<u2").reshape(-1), a.shape

def pack_words(a):
    """Preserve every BF16 payload bit, shape and length; raw fallback per block."""
    words, shape = _words(a)
    if words.size > MAX_WORDS or len(shape) > 16 or any(d > MAX_WORDS for d in shape):
        raise ValueError("shape too large")
    result = bytearray(MAGIC + bytes([len(shape)]))
    for d in shape:
        result.extend(struct.pack("<I", d))
    for start in range(0, words.size, BLOCK):
        block = words[start:start+BLOCK]
        raw = block.tobytes()
        values = block.tolist()
        table = sorted(Counter(values).items(), key=lambda p: (-p[1], p[0]))[:256]
        table = [v for v, _ in table]
        positions = {v: i for i,v in enumerate(table)}
        bitmap = bytearray((len(values)+7)//8)
        indices = bytearray(len(values))
        exceptions = bytearray()
        for i,v in enumerate(values):
            if v in positions:
                indices[i] = positions[v]
            else:
                bitmap[i//8] |= 1 << (i%8)
                exceptions.extend(struct.pack("<H", v))
        body = struct.pack("<H",len(table)) + np.asarray(table,dtype="<u2").tobytes() + indices + bitmap + exceptions
        # Exponent-only dictionary: preserve sign and mantissa exactly.
        exps=[(v>>7)&255 for v in values]
        et=[v for v,_ in sorted(Counter(exps).items(),key=lambda p:(-p[1],p[0]))[:15]]
        ei={v:i for i,v in enumerate(et)}
        nibs=bytearray((len(values)+1)//2)
        low=bytearray()
        tail=bytearray()
        for i,v in enumerate(values):
            e=exps[i]; j=ei.get(e,15)
            nibs[i//2]|=j<<(4*(i%2))
            low.append(((v>>8)&128)|(v&127))
            if j==15:tail.append(e)
        ebody=bytes([len(et)])+bytes(et)+nibs+low+tail
        mode,payload=min([(0,raw),(1,body),(2,ebody)],key=lambda p:len(p[1]))
        result.extend(struct.pack("<BII", mode, len(payload), zlib.crc32(raw)))
        result.extend(payload)
    return bytes(result)

def unpack_words(encoded, *, max_words=MAX_WORDS):
    data = memoryview(encoded)
    if len(data)<5 or bytes(data[:4])!=MAGIC or data[4]>16:
        raise ValueError("invalid header")
    rank=data[4]; pos=5+rank*4
    if len(data)<pos: raise ValueError("truncated shape")
    shape=struct.unpack_from("<"+"I"*rank,data,5)
    n=math.prod(shape)
    if not isinstance(max_words,int) or max_words<0 or max_words>MAX_WORDS:
        raise ValueError("invalid max_words")
    if n>max_words or any(d>MAX_WORDS for d in shape): raise ValueError("shape exceeds bound")
    # Require a full minimum record for every claimed block before allocating.
    if len(data)-pos < 9*((n+BLOCK-1)//BLOCK): raise ValueError("truncated blocks")
    chunks=[]
    for start in range(0,n,BLOCK):
        count=min(BLOCK,n-start)
        if pos+9>len(data): raise ValueError("truncated block header")
        mode,size,crc=struct.unpack_from("<BII",data,pos); pos+=9
        if size>2*count or pos+size>len(data): raise ValueError("invalid payload size")
        body=data[pos:pos+size]; pos+=size
        if mode==0:
            if size!=2*count: raise ValueError("raw block length")
            raw=bytes(body)
        elif mode==1:
            if size<2: raise ValueError("truncated dictionary")
            k=struct.unpack_from("<H",body)[0]
            cut=2+2*k
            mask_end=cut+count+(count+7)//8
            if not 1<=k<=min(count,256) or mask_end>size: raise ValueError("invalid dictionary layout")
            table=np.frombuffer(body[2:cut],dtype="<u2")
            if len(set(table.tolist()))!=k: raise ValueError("duplicate dictionary values")
            idx=body[cut:cut+count]; mask=body[cut+count:mask_end]
            if count%8 and mask[-1]>>(count%8): raise ValueError("invalid padding bits")
            exceptions=body[mask_end:]; needed=sum(int(v).bit_count() for v in mask)
            if len(exceptions)!=2*needed: raise ValueError("exception length mismatch")
            output=np.empty(count,dtype="<u2"); j=0
            for i in range(count):
                if mask[i//8]>>(i%8)&1:
                    if idx[i]!=0: raise ValueError("noncanonical exception index")
                    output[i]=struct.unpack_from("<H",exceptions,j)[0]; j+=2
                else:
                    if idx[i]>=k: raise ValueError("dictionary index out of range")
                    output[i]=table[idx[i]]
            raw=output.tobytes()
        elif mode==2:
            if not size:raise ValueError("truncated exponent block")
            k=body[0]; cut=1+k; end=cut+(count+1)//2
            if not 1<=k<=min(count,15) or end+count>size:raise ValueError("invalid exponent layout")
            table=body[1:cut]
            if len(set(table))!=k:raise ValueError("duplicate exponent")
            nibs=body[cut:end]; low=body[end:end+count]; tail=body[end+count:]
            if count%2 and nibs[-1]>>4:raise ValueError("invalid padding nibble")
            output=np.empty(count,dtype="<u2");j=0
            for i in range(count):
                idx=(nibs[i//2]>>(4*(i%2)))&15
                if idx==15:
                    if j>=len(tail):raise ValueError("truncated exponent exception")
                    e=tail[j];j+=1
                elif idx<k:e=table[idx]
                else:raise ValueError("invalid exponent index")
                output[i]=((low[i]&128)<<8)|(e<<7)|(low[i]&127)
            if j!=len(tail):raise ValueError("extra exponent exceptions")
            raw=output.tobytes()
        else: raise ValueError("invalid mode")
        if zlib.crc32(raw)!=crc: raise ValueError("checksum mismatch")
        chunks.append(raw)
    if pos!=len(data): raise ValueError("trailing bytes")
    return np.frombuffer(b"".join(chunks),dtype="<u2").copy().reshape(shape)

def exact_dot_integers(a,b):
    """Finite BF16 exact dot as integer * 2**-266; no floating rounding."""
    a,_=_words(a); b,_=_words(b)
    if len(a)!=len(b): raise ValueError("different lengths")
    def scaled(v):
        exp=(v>>7)&255
        if exp==255: raise ValueError("nonfinite BF16")
        sig=(v&127)+(128 if exp else 0)
        return (-sig if v>>15 else sig) << max(0,exp-1)
    def shift_add(x,y):
        sign = -1 if y < 0 else 1
        y = abs(y); acc = 0
        while y:
            low = y & -y
            acc += x << (low.bit_length()-1)
            y ^= low
        return -acc if sign < 0 else acc
    return sum(shift_add(scaled(x),scaled(y)) for x,y in zip(a.tolist(), b.tolist())), -266

def fixtures():
    rng=np.random.default_rng(2512)
    cases={
        "all_words": np.arange(65536,dtype=np.uint16),
        "repeated": rng.integers(0,128,65536,dtype=np.uint16),
        "bf16_like": ((rng.integers(118,130,65536,dtype=np.uint16)<<7) |
                      rng.integers(0,128,65536,dtype=np.uint16) |
                      (rng.integers(0,2,65536,dtype=np.uint16)<<15)),
        "uniform": rng.integers(0,65536,65536,dtype=np.uint16)
    }
    out={}
    for name,a in cases.items():
        p=pack_words(a)
        if not np.array_equal(unpack_words(p),a): raise RuntimeError("word mismatch")
        out[name]={"raw_bytes":a.nbytes,"encoded_bytes":len(p),"zlib_bytes":len(zlib.compress(a.tobytes()))}
    return {"mode":"fixture","checks_passed":True,"seed":2512,"cases":out,"model_timings":None}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test",action="store_true")
    group.add_argument("--study",action="store_true")
    group.add_argument("--words",help="approved local .npy uint16 array; storage study only")
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(fixtures(),sort_keys=True));return 0
    if args.words:
        a=np.load(args.words,allow_pickle=False,mmap_mode="r")
        p=pack_words(a); check=np.array_equal(unpack_words(p),a)
        print(json.dumps({"mode":"storage-only","checks_passed":bool(check),"raw_bytes":a.nbytes,"encoded_bytes":len(p),"zlib_bytes":len(zlib.compress(a.tobytes()))}))
        return 0 if check else 1
    print(json.dumps({"mode":"study","verdict":"blocked","reason":"No locally approved BF16 NeoX checkpoint/verified ArtCog runtime supplied; no measured scorer traces emitted"}))
    return 2

if __name__=="__main__":
    raise SystemExit(main())
