"""Generate independent cross-ancestor native test input; preserve interface."""
from benchmark_r39plus_lowweight import synd
from pathlib import Path
import struct,random,json,sys,hashlib
def registers(p):
    with open(p,'rb') as f:
        h=f.read(104);nq,nb,nr=struct.unpack_from('<III',h,20);regs={}
        for _ in range(nr):
            k,n=struct.unpack('<QQ',f.read(16));assert k==0;d=f.read(n);s,v=struct.unpack_from('<II',d);name=d[8:8+s].decode();regs[name]=struct.unpack_from('<'+'I'*v,d,8+s)
    return nq,nb,regs
def main():
    source,target,output,meta=sys.argv[1:];nq,nb,regs=registers(source);assert registers(target)==(nq,nb,regs)
    q=[0]*nq;b=[0]*nb;expect=0;rows=[];rng=random.Random(39004570)
    for lane,w in enumerate(list(range(36))+list(range(1,29))):
        e={j:rng.randrange(1,4096) for j in rng.sample(range(4095),w)};s=synd(e);masks=[rng.randrange(4096) for j in range(4095)]
        for j,v in enumerate(s):
            for k,x in enumerate(regs['S'+str(j)]):q[x&0x7fffffff]|=((v>>k)&1)<<lane
        for j,v in enumerate(masks):
            for k,x in enumerate(regs['E'+str(j)]):b[x]|=((v>>k)&1)<<lane
        expect|=(sum((v&masks[j]).bit_count() for j,v in e.items())%2)<<lane;rows.append(w)
    data=struct.pack('<'+'Q'*(len(q)+len(b)+1),*q,*b,expect)
    Path(output).write_bytes(data);Path(meta).write_text(json.dumps(dict(seed=39004570,weights=rows,expected_phase=expect,input_sha256=hashlib.sha256(data).hexdigest()),indent=2)+'\n')
if __name__=='__main__':main()
