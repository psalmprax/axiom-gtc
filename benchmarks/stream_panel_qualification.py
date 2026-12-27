"""Independent per-prompt quality replay + strict paired holdout admission.
No route is reselected on the holdout. Conventional-runtime defeat is not
inferred from a same-native-kernel improvement.
"""
import argparse,json,math,hashlib
from pathlib import Path
import torch,numpy as np,onnxruntime as ort,pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer
from axiom_gtc.native_neox import NativeNeoX
from axiom_gtc.competitive_admission import select_competitive,compare_confirmed_latency
from onnx_native_model import FixedNeoX

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--baseline-library',type=Path,required=True);p.add_argument('--candidate-library',type=Path,required=True);p.add_argument('--results',type=Path,required=True);a=p.parse_args();r=json.loads((a.results/'results.json').read_text());meta=r['metadata'];torch.set_num_threads(meta['threads']);torch.set_num_interop_threads(1)
 def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
 if sha(a.corpus)!=meta['dataset_sha256'] or sha(a.snapshot/'model.safetensors')!=meta['checkpoint_sha256'] or sha(a.baseline_library)!=meta['native_library_sha256']['stage'] or sha(a.candidate_library)!=meta['native_library_sha256']['candidate']:raise ValueError('replay digest')
 m=AutoModelForCausalLM.from_pretrained(a.snapshot,local_files_only=True,use_safetensors=True,trust_remote_code=False,dtype=torch.float32).eval().requires_grad_(False);tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False);allids=tok('\n\n'.join(pq.read_table(a.corpus,columns=['text']).column('text').to_pylist()),return_tensors='pt',add_special_tokens=False,verbose=False).input_ids;prompts=[allids[:,i:i+130].contiguous() for i in meta['prompt_offsets']]
 if hashlib.sha256(b''.join(z.numpy().tobytes() for z in prompts)).hexdigest()!=meta['prompt_sha256']:raise ValueError('prompt digest')
 engines={'native16':NativeNeoX(m,a.baseline_library,bits=16,vocab_bits=16,threads=meta['threads'],capacity=160),'stream16':NativeNeoX(m,a.candidate_library,bits=16,vocab_bits=16,threads=meta['threads'],capacity=160),'native8':NativeNeoX(m,a.baseline_library,bits=8,vocab_bits=16,threads=meta['threads'],capacity=160)}
 for e in engines.values():e.enable_final_layer_pruning()
 engines['stream16'].enable_stream_panels(min_rows=meta['candidate_min_rows']);out=[]
 try:
  with torch.inference_mode():
   for row in r['rows']:
    n,last=row['length'],row['last_only'];fixed=FixedNeoX(m,n,0,last).eval();empty=torch.empty(0);so=ort.SessionOptions();so.intra_op_num_threads=meta['threads'];so.inter_op_num_threads=1;fp=ort.InferenceSession(str(a.results/f'fp32-{n}-{int(last)}.onnx'),sess_options=so,providers=['CPUExecutionProvider']);q=ort.InferenceSession(str(a.results/f'int8-{n}-{int(last)}.onnx'),sess_options=so,providers=['CPUExecutionProvider']);routes=list(row['quality']['calibration']);quals=[{k:[] for k in routes} for _ in range(2)]
    for i,prompt in enumerate(prompts):
     part=int(i>=len(prompts)//2);ids=prompt[:,:n].contiguous();ref=m(ids,use_cache=False).logits
     if last:ref=ref[:,-1:]
     for k in routes:
      if k=='torch_explicit':y=fixed(ids,empty)[0]
      elif k.startswith('onnx'):
       ss=fp if k=='onnx_fp32' else q;args={v.name:ids.numpy() if v.name=='ids' else empty.numpy() for v in ss.get_inputs()};y=ss.run(['logits'],args)[0]
      else:engines[k].reset();y=engines[k].run(ids.numpy()[0],last_only=last)
      y=torch.as_tensor(y).reshape_as(ref);quals[part][k].append(float((y.argmax(-1)==ref.argmax(-1)).double().mean()))
    qual=[];lat=[]
    for i,part in enumerate(('calibration','holdout')):
     qual.append({k:{'top1_agreement':v['agreement'],'minimum_prompt_agreement':min(quals[i][k]),'nll_delta':v['nll_delta'],'positions':v['positions']} for k,v in row['quality'][part].items()});lat.append({k:v['median_ns'] for k,v in row['latency'][part].items()})
     for k in routes:
      if abs(sum(quals[i][k])/len(quals[i][k])-qual[i][k]['top1_agreement'])>1e-12:raise ArithmeticError('independent agreement mismatch')
    policy={'min_top1':.98,'max_nll_delta':.005};c=select_competitive(lat[0],qual[0],**policy);h=select_competitive(lat[1],qual[1],**policy);admit=c['admitted'];choice=c['selected'];fixed_quality=choice if choice in h['admitted'] else None
    if n>=meta['candidate_min_rows']:
     choose_native=next((k for k in admit if k in ('native16','native8','stream16')),None)
    else:choose_native=next((k for k in admit if k in ('native16','native8')),None) # no workspace benefit on exact fallback
    native_fixed={'calibration_selected':choose_native,'confirmed_route':choose_native if choose_native in h['admitted'] else None,'holdout_admitted':h['admitted']};comparisons={k:compare_confirmed_latency(native_fixed,row['holdout_samples_ns'],baseline=k) for k in routes if k.startswith(('onnx','torch'))}
    stream_fixed={'calibration_selected':'stream16','confirmed_route':'stream16' if 'stream16' in admit and 'stream16' in h['admitted'] else None,'holdout_admitted':h['admitted']};vs_stage=compare_confirmed_latency(stream_fixed,row['holdout_samples_ns'],baseline='native16');vs_external={k:compare_confirmed_latency(stream_fixed,row['holdout_samples_ns'],baseline=k) for k in routes if k.startswith(('onnx','torch'))};external_admitted=[v for v in vs_external.values() if v['baseline_quality_admitted']]
    rec={'length':n,'last_only':last,'quality_replay':{'calibration':qual[0],'holdout':qual[1]},'fixed_all_route':choice,'fixed_all_route_quality_confirmed':fixed_quality,'strict_native_selected':choose_native,'strict_native_quality_confirmed':native_fixed['confirmed_route'],'strict_native_vs_external':comparisons,'stream_vs_stage':vs_stage,'stream_vs_external':vs_external,'stream_beats_all_admitted_external':bool(external_admitted) and all(v['paired_prompt_gate_passed'] for v in external_admitted),'stream_deployable_same_native':bool(n>=meta['candidate_min_rows'] and 'stream16' in admit and lat[0]['stream16']<lat[0]['native16'] and vs_stage['paired_prompt_gate_passed'])};out.append(rec);(a.results/'qualification.json').write_text(json.dumps({'policy':policy,'rows':out},indent=2)+'\n');print(n,last,rec['stream_vs_stage']['paired_prompt_gate_passed'],rec['stream_beats_all_admitted_external'],rec['stream_deployable_same_native'],choice,flush=True);del fp,q
 finally:
  for e in engines.values():e.close()
if __name__=='__main__':main()
