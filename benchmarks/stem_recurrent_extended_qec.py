"""Actual learned extended arithmetic on the selected 64-data/12-logical simulator."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_recurrent_extended as ext
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

def run(carry,product):
    torch.set_num_threads(1)
    def cases(a,p):
        return {"multiply":ext.multiply(a,p,[("17","23"),("99","99")]),
                "divide":ext.divide(a,[("391","17"),("999","9")]),
                "fraction":ext.fractions(a,p,[("1","2","1","3")],"+")}
    ref=cases(ext.load_model("hybrid",carry),ext.load_model("hybrid",product))
    assert ref=={"multiply":["391","9801"],"divide":[("23","0"),("111","0")],"fraction":[("5","6")]}
    code=parity_twelve_css64();xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd)
    panels={}
    try:
        for weight in (1,5):
            models=[ext.load_model("hybrid",carry),ext.load_model("hybrid",product)]
            enc=[]
            for i,m in enumerate(models):
                old=m.block2.ffn.circuit
                new=EncodedCircuit(code,dec,weight,261235+weight+i);new.load_state_dict(old.state_dict())
                m.block2.ffn.circuit=new.eval();enc.append(new)
            start=time.perf_counter();got=cases(*models)
            assert got==ref
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3,"answers":got,"ideal_recovery_rounds":sum(x.rounds for x in enc),"seconds":time.perf_counter()-start}
    finally:xd.close();zd.close()
    return {"scope":"Actual trained carry and product hybrid circuits replayed during five composed arithmetic answers, ideal syndrome and abstract gates only, no physical extraction/hardware/quantum speed claim.","target_mask":str(TWELVE_TARGET_MASK),"carry_sha256":hashlib.sha256(carry.read_bytes()).hexdigest(),"product_sha256":hashlib.sha256(product.read_bytes()).hexdigest(),"baseline":ref,"panels":panels}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--carry",type=Path,required=True);p.add_argument("--product",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.carry,a.product),indent=2)+"\n")
