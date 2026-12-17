"""H40 matched CPU projection comparisons with installed external runtimes.

Different quantization strategies have different numerical errors. Report
error and latency together, never infer end-to-end serving superiority.
"""
import json,os,statistics,tempfile,time
from pathlib import Path
import numpy as np
import torch
import onnx
from onnx import helper,TensorProto,numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic,QuantType
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.packed_tiled import PackedTiled
from axiom_gtc.packed_prefill import PackedPrefill
from axiom_gtc.residual_int8 import ResidualInt8
from axiom_gtc.persistent_quantized import PersistentQuantized

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(2026)
    lib=os.environ['GTC_NATIVE_LIBRARY']
    for n,o in ((256,256),(768,768),(1024,1024)):
        w=torch.randn(o,n)*.05
        a,b=torch.randn(8,n),torch.randn(9,n);plan=MixedLinear(w,a,b,atol=.03,rtol=.03);packed=PackedTiled(plan,lib);prefill=PackedPrefill(plan,lib);residual=ResidualInt8(plan,lib,activation_atol=.02);residual_torch=ResidualInt8(plan,lib,activation_atol=.02,backend='torch')
        mod=torch.nn.Sequential(torch.nn.Linear(n,o,bias=False)).eval().requires_grad_(False);mod[0].weight.copy_(w)
        qmod=None
        if 'x86' in torch.backends.quantized.supported_engines or 'fbgemm' in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine='x86' if 'x86' in torch.backends.quantized.supported_engines else 'fbgemm'
            qmod=torch.ao.quantization.quantize_dynamic(mod,{torch.nn.Linear},dtype=torch.qint8)
        amx=ResidualInt8(plan,lib,activation_atol=.02,backend='amx')
        persistent=PersistentQuantized(plan,lib,a,b,atol=.06,rtol=.03)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dense=root/'dense.onnx';qfile=root/'int8.onnx'
            graph=helper.make_graph([helper.make_node('MatMul',['x','w'],['y'])],'projection',[helper.make_tensor_value_info('x',TensorProto.FLOAT,[None,n])],[helper.make_tensor_value_info('y',TensorProto.FLOAT,[None,o])],[numpy_helper.from_array(w.T.contiguous().numpy(),'w')])
            model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=10);onnx.checker.check_model(model);onnx.save(model,str(dense))
            quantize_dynamic(str(dense),str(qfile),per_channel=True,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul'])
            so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
            fp=ort.InferenceSession(str(dense),sess_options=so,providers=['CPUExecutionProvider']);q=ort.InferenceSession(str(qfile),sess_options=so,providers=['CPUExecutionProvider'])
            for r in (1,4,16,32):
                x=torch.randn(r,n);xn=x.numpy();reference=x@w.T
                routes={'torch_fp32':lambda:mod(x),'onnx_fp32':lambda:fp.run(None,{'x':xn})[0],'onnx_dynamic_int8':lambda:q.run(None,{'x':xn})[0],'axiom_tiled':lambda:packed.apply(x),'axiom_prefill':lambda:prefill.apply(x),'axiom_residual_int8':lambda:residual.apply(x),'axiom_residual_torch':lambda:residual_torch.apply(x),'axiom_persistent_int8':lambda:persistent.apply(x)}
                if amx._amx():routes['axiom_amx_int8']=lambda:amx.apply(x)
                if qmod is not None:routes['torch_dynamic_int8']=lambda:qmod(x)
                errors={};times={k:[] for k in routes}
                for k,fn in routes.items():
                    y=torch.as_tensor(fn());diff=y-reference
                    if not torch.isfinite(y).all():raise RuntimeError('nonfinite baseline')
                    errors[k]=dict(max_abs=float(diff.abs().max()),mse=float(diff.square().mean()))
                    for _ in range(3):fn()
                keys=list(routes)
                for j in range(15):
                    for k in keys[j%len(keys):]+keys[:j%len(keys)]:
                        t=time.perf_counter_ns();routes[k]();times[k].append(time.perf_counter_ns()-t)
                print(json.dumps(dict(shape=[r,n,o],median_ns={k:statistics.median(v) for k,v in times.items()},errors=errors,residual_admission=residual.apply_with_report(x)[1],persistent_admission=persistent.report(),amx_available=bool(amx._amx()),axiom_logical_weight_bytes=plan.storage_bytes,dense_logical_weight_bytes=w.numel()*4,onnx_file_bytes=dense.stat().st_size,onnx_int8_file_bytes=qfile.stat().st_size,torch=torch.__version__,onnxruntime=ort.__version__,torch_quantized_engine=torch.backends.quantized.engine)),flush=True)
if __name__=='__main__':main()
