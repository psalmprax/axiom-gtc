"""Optional TensorFlow CPU and PyTorch CUDA checks; never fabricate unavailable data."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['TF_NUM_INTRAOP_THREADS']='1';os.environ['TF_NUM_INTEROP_THREADS']='1'
import argparse,json,random,time,statistics,resource
import numpy as np
from axiom_gtc.neural_backend import NeuralCPU,blocked_attention

def main():
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);p.add_argument('--require-tensorflow',action='store_true');p.add_argument('--cuda',action='store_true');args=p.parse_args()
    e=NeuralCPU(args.library);r=np.random.default_rng(631);rr=random.Random(631)
    try:import tensorflow as tf
    except ImportError:
        if args.require_tensorflow:raise
        tf=None
    if tf is None:print(json.dumps({'backend':'tensorflow','status':'unavailable'}))
    else:
        tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(1)
        for d,shape,ks in ((1,(4096,),(31,)),(2,(64,64),(5,5)),(3,(16,16,16),(3,3,3))):
            for density in (.05,1.):
                x=r.integers(-127,128,(1,4,*shape),dtype=np.int8);w=r.integers(-8,8,(8,2,*ks),dtype=np.int8);w[r.random(w.shape)>density]=0
                def tf_call():
                    with tf.device('/CPU:0'):
                        xx=tf.convert_to_tensor(np.moveaxis(x.astype(np.float64),1,-1))
                        ww=np.transpose(w.astype(np.float64),tuple(range(2,w.ndim))+(1,0))
                        yy=tf.concat([tf.nn.convolution(part,tf.convert_to_tensor(filt),padding='VALID') for part,filt in zip(tf.split(xx,2,axis=-1),np.split(ww,2,axis=-1))],axis=-1)
                        return np.moveaxis(yy.numpy(),-1,1).astype(np.int64)
                calls=(lambda:e.cross_correlation(x,w,groups=2),tf_call)
                ref=calls[0]();assert np.array_equal(calls[1](),ref)
                times=[[],[]]
                for _ in range(7):
                    order=[0,1];rr.shuffle(order)
                    for i in order:
                        t=time.perf_counter_ns();z=calls[i]();times[i].append((time.perf_counter_ns()-t)/1000);assert np.array_equal(z,ref)
                print(json.dumps({'backend':'tensorflow','version':tf.__version__,'device':'cpu','dimensions':d,'density':density,'groups':2,'native_us':statistics.median(times[0]),'tf_float64_us':statistics.median(times[1]),'exact':True,'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
    if args.cuda:
        try:import torch
        except ImportError:torch=None
        if torch is None or not torch.cuda.is_available():
            print(json.dumps({'backend':'torch_cuda','status':'unavailable'}));return
        for n in (256,1024):
            q,k,v=[torch.randn(1,2,n,32,device='cuda') for _ in range(3)]
            calls=(lambda:blocked_attention(q,k,v,block=64,causal=True),lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True))
            ref=calls[1]();torch.testing.assert_close(calls[0](),ref,rtol=2e-5,atol=2e-6)
            for name,call in zip(('blocked','sdpa'),calls):
                times=[];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for _ in range(7):
                    torch.cuda.synchronize();t=time.perf_counter_ns();z=call();torch.cuda.synchronize();times.append((time.perf_counter_ns()-t)/1000)
                    torch.testing.assert_close(z,ref,rtol=2e-5,atol=2e-6)
                print(json.dumps({'backend':'torch_cuda','device':torch.cuda.get_device_name(),'method':name,'tokens':n,'wall_us':statistics.median(times),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'native_cuda':False}),flush=True)
if __name__=='__main__':main()
