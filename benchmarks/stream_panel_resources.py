"""One route per process, resident and high-water memory on actual pinned model.
Linux VmRSS/VmHWM and resource.ru_maxrss are process-level measurements,
not per-allocator accounting. Timed entry point uses identical 64-token IDs.
"""
import argparse,ctypes,gc,json,resource,time,statistics
from pathlib import Path
import numpy as np
import torch
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
from axiom_gtc.native_neox import NativeNeoX
from onnx_native_model import FixedNeoX
import pyarrow.parquet as pq

def memory():
 r={}
 for line in Path('/proc/self/status').read_text().splitlines():
  if line.startswith(('VmRSS:','VmHWM:')):
   k,v,_=line.split();r[k[:-1]+'_bytes']=int(v)*1024
 r['ru_maxrss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;return r

def cleanup():
 gc.collect()
 try:ctypes.CDLL('libc.so.6').malloc_trim(0)
 except (OSError,AttributeError):pass

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--library',type=Path);p.add_argument('--onnx',type=Path);p.add_argument('--route',choices=('native16','stream16','native8','torch','onnx_fp32','onnx_int8'),required=True);p.add_argument('--threads',type=int,default=2);a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False);ids=tok('\n\n'.join(pq.read_table(a.corpus,columns=['text']).column('text').to_pylist()),return_tensors='pt',add_special_tokens=False,verbose=False).input_ids[:,47003:47067].contiguous();del tok;cleanup();pre=memory();t=time.perf_counter();engine=None
 if a.route.startswith(('native','stream')):
  c=AutoConfig.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False);engine=NativeNeoX.from_safetensors(c,a.snapshot,a.library,capacity=160,threads=a.threads,bits=8 if a.route=='native8' else 16,vocab_bits=16);engine.enable_final_layer_pruning()
  if a.route=='stream16':engine.enable_stream_panels(min_rows=32)
  cap=engine.buffer_capacity_bytes()
  def fn():engine.reset();return engine.run(ids.numpy()[0],last_only=False)
 elif a.route=='torch':
  m=AutoModelForCausalLM.from_pretrained(a.snapshot,local_files_only=True,use_safetensors=True,trust_remote_code=False,dtype=torch.float32).eval().requires_grad_(False);fixed=FixedNeoX(m,64,0,False).eval();empty=torch.empty(0);cap=None
  def fn():return fixed(ids,empty)[0]
 else:
  import onnxruntime as ort
  so=ort.SessionOptions();so.intra_op_num_threads=a.threads;so.inter_op_num_threads=1;so.add_session_config_entry('session.intra_op.allow_spinning','0');so.add_session_config_entry('session.inter_op.allow_spinning','0');sess=ort.InferenceSession(str(a.onnx),sess_options=so,providers=['CPUExecutionProvider']);args={v.name:ids.numpy() if v.name=='ids' else np.empty(0,dtype=np.float32) for v in sess.get_inputs()};cap=None
  def fn():return sess.run(['logits'],args)[0]
 setup=time.perf_counter()-t;cleanup();resident=memory();times=[]
 with torch.inference_mode():
  y=fn();del y;cleanup();warm=memory()
  for _ in range(5):
   t=time.perf_counter_ns();y=fn();times.append(time.perf_counter_ns()-t);del y
 cleanup();end=memory();print(json.dumps({'route':a.route,'setup_seconds':setup,'before_load':pre,'resident_after_load':resident,'after_warm':warm,'end':end,'owned_capacity':cap,'latency_ns':times,'median_ns':statistics.median(times),'scope':'fresh process; includes imported runtime libraries and temporary setup; 64-token all logits; input tokenization excluded'},indent=2));
 if engine:engine.close()
if __name__=='__main__':main()
