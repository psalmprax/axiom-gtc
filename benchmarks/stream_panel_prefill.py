"""Matched real pretrained GPT-NeoX AVX2 prefill: transient panel vs exact
stage row-dot native and dense/ONNX controls. No model download here; supply
pinned snapshot and independently hashed corpus. Fixed calibration/holdout
prompt offsets, same inputs, no test-set route tuning, setup excluded from
timings. Process RSS is deliberately measured by a separate entry point.
"""
import argparse,hashlib,json,math,statistics,time,resource,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from axiom_gtc.native_neox import NativeNeoX
from onnx_native_model import FixedNeoX
from standard_corpus import SHA,REV
from onnxruntime.quantization import quantize_dynamic,QuantType
import onnxruntime as ort,onnx,pyarrow.parquet as pq

# Deliberately disjoint from prior offsets 8192+4096*i, 98304 and 81920.
OFFSETS=(1131,5573,10013,15119,20321,26831,33917,40751,47003,53987,61237,69539,77213,91283,106397,121037)
SHAPES=((8,False),(64,False),(64,True),(128,True))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def med(x):return statistics.median(x)
def p95(x):return sorted(x)[math.ceil(.95*len(x))-1]
def summary(rows):
 return {k:{'median_ns':med(v),'p95_ns':p95(v),'samples':len(v)} for k,v in rows.items()}
def errors(stats):
 return {k:{'agreement':v['correct']/v['positions'],'nll_delta':(v['loss']-v['ref'])/v['positions'],'max_abs':v['max_abs'],'positions':v['positions']} for k,v in stats.items()}
def eligible(row):return row['agreement']>=.98 and row['nll_delta']<=.005

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',required=True,type=Path);p.add_argument('--corpus',required=True,type=Path);p.add_argument('--baseline-library',required=True,type=Path);p.add_argument('--candidate-library',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--threads',type=int,default=2);p.add_argument('--repeats',type=int,default=3);p.add_argument('--shapes',default='all');a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True)
 if sha(a.corpus)!=SHA:raise ValueError('dataset digest')
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 m=AutoModelForCausalLM.from_pretrained(a.snapshot,local_files_only=True,use_safetensors=True,trust_remote_code=False,dtype=torch.float32).eval().requires_grad_(False)
 tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False)
 ids_all=tok('\n\n'.join(pq.read_table(a.corpus,columns=['text']).column('text').to_pylist()),return_tensors='pt',add_special_tokens=False,verbose=False).input_ids
 prompts=[ids_all[:,i:i+130].contiguous() for i in OFFSETS]
 if any(z.shape!=(1,130) for z in prompts):raise ValueError('prompt coverage')
 engines={'native16':NativeNeoX(m,a.baseline_library,bits=16,vocab_bits=16,threads=a.threads,capacity=160),'stream16':NativeNeoX(m,a.candidate_library,bits=16,vocab_bits=16,threads=a.threads,capacity=160),'native8':NativeNeoX(m,a.baseline_library,bits=8,vocab_bits=16,threads=a.threads,capacity=160)}
 for n,e in engines.items():e.enable_final_layer_pruning()
 scratch=engines['stream16'].enable_stream_panels(min_rows=32)
 meta={'source_model':'EleutherAI/pythia-70m','source_revision':'a39f36b100fe8a5377810d56c3f4789b9c53ac42','checkpoint_sha256':sha(a.snapshot/'model.safetensors'),'config_sha256':sha(a.snapshot/'config.json'),'tokenizer_sha256':sha(a.snapshot/'tokenizer.json'),'dataset_revision':REV,'dataset_sha256':SHA,'prompt_offsets':OFFSETS,'prompt_sha256':hashlib.sha256(b''.join(z.numpy().tobytes() for z in prompts)).hexdigest(),'parameters':sum(x.numel() for x in m.parameters()),'threads':a.threads,'torch':torch.__version__,'onnxruntime':ort.__version__,'native_library_sha256':{'stage':sha(a.baseline_library),'candidate':sha(a.candidate_library)},'candidate_stream_scratch':scratch,'candidate_min_rows':32,'native_capacity_bytes':{k:v.buffer_capacity_bytes() for k,v in engines.items()},'native_weight_bytes':{k:v.weight_bytes for k,v in engines.items()}}
 (a.output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print('METADATA',json.dumps(meta),flush=True)
 all_results=[]
 try:
  with torch.inference_mode():
   for length,last in SHAPES:
    if a.shapes!='all' and f'{length}:{int(last)}' not in a.shapes.split(','):continue
    fixed=FixedNeoX(m,length,0,last).eval();empty=torch.empty(0);path=a.output/f'fp32-{length}-{int(last)}.onnx';qpath=a.output/f'int8-{length}-{int(last)}.onnx';ids=prompts[0][:,:length].contiguous()
    t=time.perf_counter();torch.onnx.export(fixed,(ids,empty),str(path),input_names=['ids','cache'],output_names=['logits','new_cache'],opset_version=17,dynamo=False,do_constant_folding=True);onnx.checker.check_model(str(path));export_s=time.perf_counter()-t
    so=ort.SessionOptions();so.intra_op_num_threads=a.threads;so.inter_op_num_threads=1;so.add_session_config_entry('session.intra_op.allow_spinning','0');so.add_session_config_entry('session.inter_op.allow_spinning','0');fp=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider']);quantize_dynamic(str(path),str(qpath),per_channel=True,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul'],extra_options={'MatMulConstBOnly':True});q=ort.InferenceSession(str(qpath),sess_options=so,providers=['CPUExecutionProvider'])
    routes=['torch_explicit','onnx_fp32','onnx_dynamic_int8','native16','stream16','native8'];parts=[{k:[] for k in routes} for _ in range(2)];stats=[{k:dict(correct=0,positions=0,loss=0.,ref=0.,max_abs=0.) for k in routes} for _ in range(2)];paired={k:[] for k in routes}
    for i,prompt in enumerate(prompts):
     part=int(i>=len(prompts)//2);ids=prompt[:,:length].contiguous();target=prompt[:,1:length+1];ref=m(ids,use_cache=False).logits
     if last:ref=ref[:,-1:];target=target[:,-1:]
     def loss(y):return float(F.cross_entropy(y.reshape(-1,y.shape[-1]),target.reshape(-1),reduction='sum'))
     ref_loss=loss(ref);ids_np=ids.numpy();f0={v.name:ids_np if v.name=='ids' else empty.numpy() for v in fp.get_inputs()};f1={v.name:ids_np if v.name=='ids' else empty.numpy() for v in q.get_inputs()}
     def invoke(k):
      if k=='torch_explicit':return fixed(ids,empty)[0]
      if k=='onnx_fp32':return fp.run(['logits'],f0)[0]
      if k=='onnx_dynamic_int8':return q.run(['logits'],f1)[0]
      return engines[k].run(ids_np[0],last_only=last)
     for k in routes:
      if k in engines:engines[k].reset()
      y=torch.as_tensor(invoke(k)).reshape_as(ref)
      if k in ('torch_explicit','onnx_fp32'):torch.testing.assert_close(y,ref,atol=.006,rtol=.0005)
      if not torch.isfinite(y).all():raise ArithmeticError('nonfinite '+k)
      v=stats[part][k];v['correct']+=int((y.argmax(-1)==ref.argmax(-1)).sum());v['positions']+=target.numel();v['loss']+=loss(y);v['ref']+=ref_loss;v['max_abs']=max(v['max_abs'],float((y-ref).abs().max()));
      if k in engines:engines[k].reset()
      invoke(k)
     sample={k:[] for k in routes}
     for r in range(a.repeats):
      j=(i+r)%len(routes)
      for k in routes[j:]+routes[:j]:
       if k in engines:engines[k].reset()
       t=time.perf_counter_ns();invoke(k);dt=time.perf_counter_ns()-t;parts[part][k].append(dt);sample[k].append(dt)
     if part:
      for k in routes:paired[k].append(sample[k])
    quality=list(map(errors,stats));latency=list(map(summary,parts));admitted=[k for k in routes if eligible(quality[0][k])];selected=min(admitted,key=lambda k:latency[0][k]['median_ns']) if admitted else None;confirmed=bool(selected and eligible(quality[1][selected]));wins=sum(med(a)<med(b) for a,b in zip(paired['stream16'],paired['native16']));n=len(paired['native16']);sign=sum(math.comb(n,k) for k in range(wins,n+1))/2**n
    r={'length':length,'last_only':last,'quality':{'calibration':quality[0],'holdout':quality[1]},'latency':{'calibration':latency[0],'holdout':latency[1]},'holdout_samples_ns':paired,'calibration_admitted':admitted,'calibration_selected':selected,'selected_quality_confirmed':confirmed,'stream_vs_stage':{'holdout_median_speedup':latency[1]['native16']['median_ns']/latency[1]['stream16']['median_ns'],'holdout_p95_speedup':latency[1]['native16']['p95_ns']/latency[1]['stream16']['p95_ns'],'prompt_wins':wins,'prompt_count':n,'one_sided_sign_p':sign},'onnx_fp32_bytes':path.stat().st_size,'onnx_int8_bytes':qpath.stat().st_size,'export_seconds':export_s};all_results.append(r);(a.output/'results.json').write_text(json.dumps({'metadata':meta,'rows':all_results},indent=2)+'\n');print('RESULT',length,last,json.dumps({k:v for k,v in r.items() if k not in ('holdout_samples_ns',)}),flush=True);del fp,q
 finally:
  for e in engines.values():e.close()
if __name__=='__main__':main()
