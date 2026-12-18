"""Matched static GPT-NeoX ONNX Runtime FP32/dynamic INT8 vs native.

Explicit eager causal graph, independently checked against the original HF
model before export. Fixed-shape prefill and one cached decode position.
Separate cache ownership is reported; no peak process memory comparison.
"""
import argparse,json,statistics,tempfile,time,hashlib,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class FixedNeoX(nn.Module):
    def __init__(self,m,length,past,last_only=False):
        super().__init__();self.m=m;self.length=length;self.past=past;self.last_only=last_only
        c=m.config;self.h=c.num_attention_heads;self.d=c.hidden_size//self.h;self.rot=int(self.d*c.rotary_pct)
        inv=1/(float(c.rotary_emb_base)**(torch.arange(0,self.rot,2,dtype=torch.float32)/self.rot))
        theta=torch.arange(past,past+length,dtype=torch.float32)[:,None]*inv[None,:]
        phase=torch.cat((theta,theta),dim=-1)
        self.register_buffer('cos',phase.cos()[None,None]);self.register_buffer('sin',phase.sin()[None,None])
        q=torch.arange(past,past+length)[:,None];k=torch.arange(past+length)[None,:]
        self.register_buffer('mask',k>q)
    def rope(self,x):
        a,b=x[...,:self.rot],x[...,self.rot:];half=self.rot//2
        return torch.cat((a*self.cos+torch.cat((-a[...,half:],a[...,:half]),dim=-1)*self.sin,b),dim=-1)
    def forward(self,ids,cache):
        x=self.m.gpt_neox.embed_in(ids);new=[]
        for i,b in enumerate(self.m.gpt_neox.layers):
            qkv=b.attention.query_key_value(b.input_layernorm(x)).reshape(1,self.length,self.h,3,self.d)
            q,k,v=[qkv[:,:,:,j,:].transpose(1,2) for j in range(3)]
            q,k=self.rope(q),self.rope(k);new.append(torch.stack((k[0],v[0])))
            if self.past:k=torch.cat((cache[i,0][None],k),dim=2);v=torch.cat((cache[i,1][None],v),dim=2)
            # Apply the same dependency reduction to the explicit baseline
            # when only the last logit is requested. K/V remain complete.
            prune=self.last_only and i+1==len(self.m.gpt_neox.layers)
            mask=self.mask[-1:] if prune else self.mask
            if prune:q=q[:,:,-1:];x=x[:,-1:]
            score=(q@k.transpose(-1,-2))*(self.d**-.5)
            p=score.masked_fill(mask,float('-inf')).softmax(-1)
            att=b.attention.dense((p@v).transpose(1,2).reshape(1,1 if prune else self.length,-1))
            if self.m.config.use_parallel_residual:x=x+att+b.mlp(b.post_attention_layernorm(x))
            else:x=x+att;x=x+b.mlp(b.post_attention_layernorm(x))
        if self.last_only:x=x[:,-1:]
        return self.m.embed_out(self.m.gpt_neox.final_layer_norm(x)),torch.stack(new)
def main():
    import onnx,onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic,QuantType
    from transformers import AutoModelForCausalLM
    from axiom_gtc.native_neox import NativeNeoX
    from safetensors.torch import load_file
    p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--library',required=True);p.add_argument('--panel-prefill-only',action='store_true');a=p.parse_args()
    root=Path(a.path);src=json.loads((root/'source.json').read_text());torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    m=AutoModelForCausalLM.from_pretrained(src['path'],local_files_only=True,use_safetensors=True,trust_remote_code=False,torch_dtype=torch.float32).eval().requires_grad_(False)
    if src['parameters']>100000000:raise ValueError('ONNX export budget')
    engines={'native_mixed':NativeNeoX.from_bundle(m.config,root/'bundle',a.library,capacity=160,threads=2)}
    panel = NativeNeoX.from_bundle(m.config,root/'bundle',a.library,capacity=160,threads=2)
    if panel.prepare_panels():
        panel.enable_final_layer_pruning()
        engines['native_panels'] = panel
    else:
        panel.close()
        if a.panel_prefill_only:
            raise RuntimeError('AVX-512 panels unavailable')
    for name in () if a.panel_prefill_only else ('native_residual','native_integer_prefill','native_blas','native_blas512','native_pruned','native_blas512_pruned'):
        op=NativeNeoX.from_bundle(m.config,root/'bundle',a.library,capacity=160,threads=2)
        if name.startswith('native_blas'):
            if not op.blas_available:op.close();continue
            op.enable_blas_prefill(tile_rows=512 if '512' in name else 128)
        if name.endswith('pruned'):op.enable_final_layer_pruning()
        op.enable_residual(.02,prefill=name=='native_integer_prefill')
        engines[name]=op
    native=engines['native_mixed']
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    from axiom_gtc.download_retry import retry_download
    import pyarrow.parquet as pq
    from standard_corpus import DATASET,REV,FILE,SHA
    from axiom_gtc.competitive_admission import select_competitive,confirm_competitive,compare_confirmed_latency,native_confirmation
    corpus=Path(retry_download(hf_hub_download,DATASET,FILE,repo_type='dataset',revision=REV))
    if hashlib.sha256(corpus.read_bytes()).hexdigest()!=SHA:raise ValueError('dataset digest')
    tok=AutoTokenizer.from_pretrained(src['path'],local_files_only=True,trust_remote_code=False)
    ids_all=tok('\n\n'.join(pq.read_table(corpus,columns=['text']).column('text').to_pylist()),return_tensors='pt',add_special_tokens=False,verbose=False).input_ids
    # Distinct contiguous held-out windows outside the default corpus prefix.
    offsets=tuple(8192+4096*i for i in range(12))
    prompts=tuple(ids_all[:,k:k+130].contiguous() for k in offsets)
    if any(x.shape!=(1,130) for x in prompts):raise ValueError('prompt coverage')
    prompt_hash=hashlib.sha256(b''.join(x.numpy().tobytes() for x in prompts)).hexdigest()
    empty=torch.empty(0)
    try:
        with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
            for length,past,last_only in ((8,0,False),(64,0,False),(64,0,True),(128,0,True),(1,8,False),(1,48,False),(1,128,False)):
                if past and a.panel_prefill_only:continue
                model=FixedNeoX(m,length,past,last_only).eval()
                x=prompts[0];ids=x[:,past:past+length].contiguous()
                c=FixedNeoX(m,past,0,True)(x[:,:past],empty)[1] if past else empty
                path=Path(tmp)/'model.onnx';qpath=Path(tmp)/'quant.onnx'
                torch.onnx.export(model,(ids,c),str(path),input_names=['ids','cache'],output_names=['logits','new_cache'],opset_version=17,dynamo=False,do_constant_folding=True)
                onnx.checker.check_model(str(path))
                quantize_dynamic(str(path),str(qpath),per_channel=True,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul'],extra_options={'MatMulConstBOnly':True})
                so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
                so.add_session_config_entry('session.intra_op.allow_spinning','0');so.add_session_config_entry('session.inter_op.allow_spinning','0')
                fp=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider']);q=ort.InferenceSession(str(qpath),sess_options=so,providers=['CPUExecutionProvider'])
                # Each runtime builds its own prefix KV state. The quantized
                # decoder must not receive the dense reference's cache.
                prefix_fp=prefix_q=None
                if past:
                    prefix=FixedNeoX(m,past,0,True).eval()
                    prefix_path=Path(tmp)/'prefix.onnx';prefix_quant=Path(tmp)/'prefix-quant.onnx'
                    torch.onnx.export(prefix,(x[:,:past].contiguous(),empty),str(prefix_path),input_names=['ids','cache'],output_names=['logits','new_cache'],opset_version=17,dynamo=False,do_constant_folding=True)
                    onnx.checker.check_model(str(prefix_path))
                    quantize_dynamic(str(prefix_path),str(prefix_quant),per_channel=True,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul'],extra_options={'MatMulConstBOnly':True})
                    prefix_fp=ort.InferenceSession(str(prefix_path),sess_options=so,providers=['CPUExecutionProvider'])
                    prefix_q=ort.InferenceSession(str(prefix_quant),sess_options=so,providers=['CPUExecutionProvider'])
                def feed(session,cache):return {j.name:ids.numpy() if j.name=='ids' else cache for j in session.get_inputs()}
                def own_cache(session):
                    if session is None:return empty.numpy()
                    prefix_ids=x[:,:past].contiguous().numpy()
                    args={j.name:prefix_ids if j.name=='ids' else empty.numpy() for j in session.get_inputs()}
                    return session.run(['new_cache'],args)[0]
                def native_prepare(name):
                    op=engines[name];op.reset()
                    if past:op.run(x[0,:past].contiguous().numpy(),last_only=True)
                routes={'torch_explicit':lambda:model(ids,c)[0],'onnx_fp32':lambda:fp.run(None,f0)[0],'onnx_dynamic_int8':lambda:q.run(None,f1)[0]}
                routes.update({name:(lambda op=op:op.run(ids[0].numpy(),last_only=last_only)) for name,op in engines.items()})
                def new_stats():return {k:dict(max_abs=0.,squared=0.,elements=0,correct=0,positions=0,nll_sum=0.,prompt_agreement=[]) for k in routes}
                stats=new_stats()
                times={k:[] for k in routes};reference_nll=0.
                partition_stats=[new_stats(),new_stats()];partition_times=[{k:[] for k in routes} for _ in range(2)];partition_ref=[0.,0.];holdout_samples={k:[] for k in routes}
                for prompt_index,x in enumerate(prompts):
                    partition=int(prompt_index>=len(prompts)//2)
                    ids=x[:,past:past+length].contiguous()
                    c=FixedNeoX(m,past,0,True)(x[:,:past],empty)[1] if past else empty
                    ref=m(x[:,:past+length],use_cache=False).logits[:,-length:]
                    target=x[:,past+1:past+length+1]
                    if last_only:ref=ref[:,-1:];target=target[:,-1:]
                    z,_=model(ids,c);torch.testing.assert_close(z,ref,atol=.003,rtol=.0003)
                    f0,f1=feed(fp,own_cache(prefix_fp)),feed(q,own_cache(prefix_q))
                    def nll(y):return float(F.cross_entropy(y.reshape(-1,y.shape[-1]),target.reshape(-1),reduction='sum'))
                    ref_loss=nll(ref);reference_nll+=ref_loss;partition_ref[partition]+=ref_loss
                    for k,fn in routes.items():
                        if k in engines:native_prepare(k)
                        y=torch.as_tensor(fn()).reshape_as(ref);diff=y-ref
                        if k=='onnx_fp32':torch.testing.assert_close(y,ref,atol=.004,rtol=.0004)
                        if not torch.isfinite(y).all():raise RuntimeError('nonfinite baseline')
                        correct=int((y.argmax(-1)==ref.argmax(-1)).sum());positions=target.numel();loss=nll(y)
                        max_abs=float(diff.abs().max());squared=float(diff.double().square().sum())
                        for r in (stats[k],partition_stats[partition][k]):
                            r['max_abs']=max(r['max_abs'],max_abs);r['squared']+=squared;r['elements']+=diff.numel();r['correct']+=correct;r['positions']+=positions;r['nll_sum']+=loss;r['prompt_agreement'].append(correct/positions)
                        for _ in range(2):
                            if k in engines:native_prepare(k)
                            fn()
                    keys=list(routes)
                    prompt_times={k:[] for k in routes}
                    for j in range(5):
                        shift=(prompt_index*5+j)%len(keys)
                        for k in keys[shift:]+keys[:shift]:
                            if k in engines:native_prepare(k)
                            t=time.perf_counter_ns();routes[k]();elapsed=time.perf_counter_ns()-t;times[k].append(elapsed);partition_times[partition][k].append(elapsed);prompt_times[k].append(elapsed)
                    if partition:
                        for k in routes:holdout_samples[k].append(prompt_times[k])
                def aggregate(s,ref_nll):return {k:dict(max_abs=r['max_abs'],mse=r['squared']/r['elements'],top1_agreement=r['correct']/r['positions'],minimum_prompt_agreement=min(r['prompt_agreement']),nll_delta=(r['nll_sum']-ref_nll)/r['positions'],positions=r['positions']) for k,r in s.items()}
                errors=aggregate(stats,reference_nll)
                part_errors=[aggregate(s,n) for s,n in zip(partition_stats,partition_ref)]
                part_med=[{k:statistics.median(v) for k,v in t.items()} for t in partition_times]
                confirmed=confirm_competitive(part_med[0],part_errors[0],part_med[1],part_errors[1])
                med={k:statistics.median(v) for k,v in times.items()}
                p95={k:sorted(v)[math.ceil(.95*len(v))-1] for k,v in times.items()}
                selection=select_competitive(med,errors)
                strict = native_confirmation(part_med[0],part_errors[0],part_med[1],part_errors[1],holdout_samples)
                print(json.dumps(dict(kind='onnx_native_model',strict_native=strict,model=src['model'],revision=src['revision'],length=length,past=past,last_only=last_only,threads=2,native_threads=native.threads,median_ns=med,p95_ns=p95,samples_per_route={k:len(v) for k,v in times.items()},errors=errors,quality_selection=selection,quality_selection_scope='descriptive pooled comparison only; not deployment selection',independent_selection=confirmed,independent_latency=compare_confirmed_latency(confirmed,holdout_samples),independent_latency_vs_onnx_int8=compare_confirmed_latency(confirmed,holdout_samples,baseline='onnx_dynamic_int8'),calibration_median_ns=part_med[0],holdout_median_ns=part_med[1],calibration_errors=part_errors[0],holdout_errors=part_errors[1],calibration_offsets=offsets[:len(offsets)//2],holdout_offsets=offsets[len(offsets)//2:],prompt_offsets=offsets,prompt_sha256=prompt_hash,dataset_revision=REV,dataset_sha256=SHA,onnx_bytes=path.stat().st_size,onnx_int8_bytes=qpath.stat().st_size,native_logical_bytes={name:op.weight_bytes for name,op in engines.items()},native_pruned_final_rows={name:op.pruned_final_rows for name,op in engines.items()},native_buffer_capacity_bytes={name:op.buffer_capacity_bytes() for name,op in engines.items()},native_blas_workspace_bytes={name:op.blas_workspace_bytes for name,op in engines.items()},native_execution_stats={name:op.residual_stats() for name,op in engines.items()},last_only_baseline_prunes_final_layer=True,cache_policy='each ONNX precision generates its own prefix cache; external input/new cache output; native persistent own cache; setup excluded',torch=torch.__version__,onnxruntime=ort.__version__)),flush=True)
                del fp,q,prefix_fp,prefix_q
    finally:
        for op in engines.values():op.close()
if __name__=='__main__':main()
