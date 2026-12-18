"""Persistent native GPT-NeoX inference, default RoPE and exact GELU subset.

The source model is used only during construction. Supports uniform rows
and validated mixed-precision sharded checkpoints.
"""
import ctypes as C
from threading import RLock
import numpy as np
class NativeNeoX:
    def __init__(self,model,library,*,bits=32,vocab_bits=None,capacity=128,threads=1,_packed=False):
        import torch
        from transformers import GPTNeoXForCausalLM
        if type(model) is not GPTNeoXForCausalLM or model.training or any(t.requires_grad or t.device.type!='cpu' or t.dtype!=torch.float32 for t in model.parameters()) or bits not in (8,16,32) or vocab_bits not in (None,8,16,32) or type(threads) is not int or not 1<=threads<=8:raise ValueError('frozen CPU GPTNeoX FP32 source required')
        c=model.config;self.v=c.vocab_size;self.d=c.hidden_size;self.depth=c.num_hidden_layers;self.cap=capacity;self.position=0;self.bits=bits;self.vocab_bits=bits if vocab_bits is None else vocab_bits
        if c.hidden_act!='gelu' or getattr(c,'rope_scaling',None) is not None or type(capacity) is not int or not 1<=capacity<=min(c.max_position_embeddings,32768):raise ValueError('unsupported NeoX config')
        rot=int(c.hidden_size//c.num_attention_heads*c.rotary_pct)
        theta=float(getattr(c,'rope_theta',c.rotary_emb_base));tied=(model.gpt_neox.embed_in.table is model.embed_out.table if hasattr(model.gpt_neox.embed_in,'table') else model.gpt_neox.embed_in.weight is model.embed_out.weight)
        self._lib=C.CDLL(str(library));self._lock=RLock();self._handle=None
        lib=self._lib
        lib.gtc_neox_create.argtypes=[C.c_size_t]*7+[C.c_float]*2+[C.c_int]*2;lib.gtc_neox_create.restype=C.c_void_p
        lib.gtc_neox_destroy.argtypes=[C.c_void_p];lib.gtc_neox_destroy.restype=None
        lib.gtc_neox_matrix.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int];lib.gtc_neox_matrix.restype=C.c_int
        lib.gtc_neox_packed_begin.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];lib.gtc_neox_packed_begin.restype=C.c_int
        lib.gtc_neox_packed_rows.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int];lib.gtc_neox_packed_rows.restype=C.c_int
        lib.gtc_neox_norm.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];lib.gtc_neox_norm.restype=C.c_int
        lib.gtc_neox_weight_bytes.argtypes=[C.c_void_p];lib.gtc_neox_weight_bytes.restype=C.c_size_t
        lib.gtc_neox_reset.argtypes=[C.c_void_p];lib.gtc_neox_reset.restype=C.c_int
        lib.gtc_neox_run.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int];lib.gtc_neox_run.restype=C.c_int
        self._handle=lib.gtc_neox_create(self.v,self.d,c.num_attention_heads,self.depth,c.intermediate_size,rot,capacity,c.layer_norm_eps,theta,int(c.use_parallel_residual),int(tied))
        if not self._handle:raise ValueError('NeoX native budget')
        lib.gtc_neox_threads.argtypes=[C.c_void_p,C.c_int];lib.gtc_neox_threads.restype=C.c_int
        self.threads=int(lib.gtc_neox_threads(self._handle,threads))
        if not self.threads:self.close();raise ValueError('native thread policy')
        def matrix(slot,mod,shape):
            if _packed and (hasattr(mod,'ops') or hasattr(mod,'table')):
                bias=getattr(mod,'bias',None);b=None if bias is None else bias.detach().contiguous().numpy()
                if lib.gtc_neox_packed_begin(self._handle,slot,None if b is None else b.ctypes.data,0 if b is None else b.size):raise ValueError('packed matrix begin')
                offset=0
                def upload(bits,ids,w,s):
                    ids=np.ascontiguousarray(ids,dtype=np.int64);w=w.detach().contiguous().numpy();s=None if s is None else s.detach().contiguous().numpy()
                    if lib.gtc_neox_packed_rows(self._handle,slot,ids.ctypes.data,len(ids),w.ctypes.data,w.size,None if s is None else s.ctypes.data,0 if s is None else s.size,bits):raise ValueError('packed rows rejected')
                if hasattr(mod,'table'):
                    q,s=mod.table.q,mod.table.s
                    if tuple(q.shape)!=shape:raise ValueError('packed vocabulary shape')
                    for i in range(0,len(q),1024):upload(16 if q.dtype==torch.int16 else 8,np.arange(i,min(i+1024,len(q))),q[i:i+1024],s[i:i+1024])
                else:
                    for op in mod.ops:
                        p=op.plan
                        if p.n!=shape[1]:raise ValueError('packed input shape')
                        if p._dense is not None:upload(32,np.arange(offset,offset+p.o),p._dense,None)
                        else:
                            for part_bits,ids,w,s in p.parts:
                                ids=ids.numpy();order=np.argsort(ids);upload(part_bits,ids[order]+offset,w[order],None if s is None else s[order])
                        offset+=p.o
                    if offset!=shape[0]:raise ValueError('packed output shape')
                    # The temporary restored model is private to from_bundle.
                    # Release each layer's packed plans as native takes ownership.
                    if isinstance(mod.ops,list):mod.ops.clear()
                    else:mod.ops=()
                return
            if tuple(mod.weight.shape)!=shape:raise ValueError('matrix shape')
            w=mod.weight.detach().contiguous().numpy();bias=getattr(mod,'bias',None);b=None if bias is None else bias.detach().contiguous().numpy()
            if b is not None and b.shape!=(shape[0],):raise ValueError('bias shape')
            if lib.gtc_neox_matrix(self._handle,slot,w.ctypes.data,w.size,None if b is None else b.ctypes.data,0 if b is None else b.size,self.vocab_bits if slot<2 else bits):raise ValueError('native matrix rejected')
        def norm(layer,*mods):
            if any(m.eps!=c.layer_norm_eps or tuple(m.weight.shape)!=(self.d,) or tuple(m.bias.shape)!=(self.d,) for m in mods):raise ValueError('normalization shape')
            w=np.concatenate([t.detach().contiguous().numpy() for m in mods for t in (m.weight,m.bias)])
            if lib.gtc_neox_norm(self._handle,layer,w.ctypes.data,w.size):raise ValueError('native norm rejected')
        try:
            matrix(0,model.gpt_neox.embed_in,(self.v,self.d))
            if not tied:matrix(1,model.embed_out,(self.v,self.d))
            for i,b in enumerate(model.gpt_neox.layers):
                j=2+4*i
                matrix(j,b.attention.query_key_value,(3*self.d,self.d));matrix(j+1,b.attention.dense,(self.d,self.d))
                matrix(j+2,b.mlp.dense_h_to_4h,(c.intermediate_size,self.d));matrix(j+3,b.mlp.dense_4h_to_h,(self.d,c.intermediate_size))
                norm(i,b.input_layernorm,b.post_attention_layernorm)
            norm(self.depth,model.gpt_neox.final_layer_norm)
            self.weight_bytes=int(lib.gtc_neox_weight_bytes(self._handle));self.cache_bytes=2*self.depth*self.cap*self.d*4
        except BaseException:self.close();raise
    @classmethod
    def from_bundle(cls,config,path,library,*,capacity=128,threads=1):
        """Restore validated sharded payloads, then copy packed rows to native.
        Body shards are loaded, checked and transferred individually. No
        full Python packed body or dense transformer body is constructed.
        """
        from accelerate import init_empty_weights
        from transformers import GPTNeoXForCausalLM
        from .sharded_bundle import restore_sharded
        def factory():
            with init_empty_weights(include_buffers=False):
                return GPTNeoXForCausalLM(config)
        model=restore_sharded(factory,path,library,kernel='prefill',_native_stream=True)
        if not hasattr(model.gpt_neox.embed_in,'table'):model.tie_weights()
        return cls(model,library,capacity=capacity,threads=threads,_packed=True)
    @property
    def blas_available(self):
        with self._lock:
            if not self._handle:raise ValueError('closed')
            self._lib.gtc_neox_blas_available.argtypes=[C.c_void_p];self._lib.gtc_neox_blas_available.restype=C.c_int
            return bool(self._lib.gtc_neox_blas_available(self._handle))
    def prepare_panels(self):
        """Opt into a bounded auxiliary AVX-512 prefill layout, or return 0."""
        with self._lock:
            if not self._handle or self.position:
                raise ValueError("configure at reset")
            fn = self._lib.gtc_neox_panels
            fn.argtypes = [C.c_void_p]
            fn.restype = C.c_size_t
            return int(fn(self._handle))

    def enable_blas_prefill(self,enabled=True,*,tile_rows=128):
        """Bounded tile dequantization plus OpenBLAS; never whole-model expansion.

        At most 8 MiB of float scratch; caller opts into larger tiles.
        """
        with self._lock:
            if not self._handle or self.position or type(enabled) is not bool or type(tile_rows) is not int or not 32<=tile_rows<=1024:raise ValueError('configure at reset')
            fn=self._lib.gtc_neox_blas_config;fn.argtypes=[C.c_void_p,C.c_int,C.c_size_t];fn.restype=C.c_int
            if fn(self._handle,int(enabled),tile_rows):raise ValueError('BLAS unavailable or incompatible thread/prefill/workspace policy')
    @property
    def blas_workspace_bytes(self):
        with self._lock:
            if not self._handle:raise ValueError('closed')
            fn=self._lib.gtc_neox_blas_workspace_bytes;fn.argtypes=[C.c_void_p];fn.restype=C.c_size_t
            return int(fn(self._handle))
    def enable_residual(self,atol=.02,*,prefill=False):
        """Opt-in AVX2/VNNI residual activation approximation for decoding and optional prefill.
        Each quantized row is admitted by a real residual bound; no full-model
        floating-point or quality certificate is implied.
        """
        with self._lock:
            if not self._handle or self.position or type(prefill) is not bool:raise ValueError('configure at reset')
            self._lib.gtc_neox_residual.argtypes=[C.c_void_p,C.c_double,C.c_int];self._lib.gtc_neox_residual.restype=C.c_int
            if self._lib.gtc_neox_residual(self._handle,float(atol),int(prefill)):raise ValueError('residual policy')
            self._lib.gtc_neox_residual_stats.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];self._lib.gtc_neox_residual_stats.restype=C.c_int
            self.weight_bytes=int(self._lib.gtc_neox_weight_bytes(self._handle))
    def enable_final_layer_pruning(self,enabled=True):
        """Skip unobserved final-layer post-QKV computation; preserve all KV."""
        with self._lock:
            if not self._handle or self.position or type(enabled) is not bool:raise ValueError('configure at reset')
            fn=self._lib.gtc_neox_prune_final;fn.argtypes=[C.c_void_p,C.c_int];fn.restype=C.c_int
            if fn(self._handle,int(enabled)):raise ValueError('pruning policy')
    @property
    def pruned_final_rows(self):
        with self._lock:
            if not self._handle:raise ValueError('closed')
            fn=self._lib.gtc_neox_pruned_final_rows;fn.argtypes=[C.c_void_p];fn.restype=C.c_uint64
            return int(fn(self._handle))
    def buffer_capacity_bytes(self):
        """Owned vector backing capacities, excluding object/allocator/BLAS overhead."""
        with self._lock:
            if not self._handle:raise ValueError('closed')
            fn=self._lib.gtc_neox_buffer_capacity
            fn.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];fn.restype=C.c_int
            z=(C.c_uint64*5)()
            if fn(self._handle,z,5):raise ValueError('capacity receipt')
            result=dict(zip(('weights','kv','scratch','residual','blas'),map(int,z)))
            result['total']=sum(result.values());return result
    def residual_stats(self):
        with self._lock:
            if not self._handle:raise ValueError('closed')
            self._lib.gtc_neox_residual_stats.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];self._lib.gtc_neox_residual_stats.restype=C.c_int
            z=(C.c_uint64*3)()
            if self._lib.gtc_neox_residual_stats(self._handle,z,3):raise ValueError('residual stats')
            return dict(vnni_available=z[0]==2,integer_isa={0:'unavailable',1:'avx2',2:'avx512vnni'}[z[0]],integer_rows=int(z[1]),fallback_rows=int(z[2]))
    def reset(self):
        with self._lock:
            if not self._handle:raise ValueError('closed')
            self._lib.gtc_neox_reset(self._handle);self.position=0
    def run(self,ids,*,last_only=False,out=None):
        if type(ids) is not np.ndarray or ids.dtype!=np.int64 or ids.ndim!=1 or not len(ids) or type(last_only) is not bool:raise ValueError('token contract')
        with self._lock:
            if not self._handle or len(ids)>self.cap-self.position or (1 if last_only else len(ids))*self.v>20000000:raise ValueError('capacity')
            a=np.ascontiguousarray(ids);shape=(1 if last_only else len(a),self.v);y=np.empty(shape,np.float32) if out is None else out
            if type(y) is not np.ndarray or y.dtype!=np.float32 or y.shape!=shape or not y.flags.c_contiguous or not y.flags.aligned or not y.flags.writeable or not a.flags.aligned or np.shares_memory(a,y):raise ValueError('output buffer')
            if self._lib.gtc_neox_run(self._handle,a.ctypes.data,len(a),y.ctypes.data,y.size,int(last_only)):raise ValueError('native execution rejected')
            self.position+=len(a);return y
    def run_range(self,ids,first,count,*,out=None):
        """Advance all tokens, materializing only the requested contiguous logits."""
        if type(ids) is not np.ndarray or ids.dtype!=np.int64 or ids.ndim!=1 or type(first) is not int or type(count) is not int or not 0<=first<len(ids) or not 1<=count<=len(ids)-first:raise ValueError('logit range')
        with self._lock:
            if not self._handle or len(ids)>self.cap-self.position or count*self.v>20000000:raise ValueError('capacity')
            a=np.ascontiguousarray(ids);shape=(count,self.v);y=np.empty(shape,np.float32) if out is None else out
            if type(y) is not np.ndarray or y.dtype!=np.float32 or y.shape!=shape or not y.flags.c_contiguous or not y.flags.aligned or not y.flags.writeable or not a.flags.aligned or np.shares_memory(a,y):raise ValueError('output buffer')
            fn=self._lib.gtc_neox_run_range
            fn.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_size_t];fn.restype=C.c_int
            if fn(self._handle,a.ctypes.data,len(a),y.ctypes.data,y.size,first,count):raise ValueError('native range rejected')
            self.position+=len(a);return y
    def windows(self, ids, first, count, *, out=None):
        """Project independent windows together on a reset engine."""
        if (type(ids) is not np.ndarray or ids.dtype != np.int64 or ids.ndim != 2
                or not 1 <= ids.size <= min(256, self.cap) or type(first) is not int
                or type(count) is not int or first < 0 or not 1 <= count <= ids.shape[1]-first):
            raise ValueError("window shape")
        with self._lock:
            if not self._handle or self.position:
                raise ValueError("reset before independent windows")
            a = np.ascontiguousarray(ids)
            shape = (len(a), count, self.v)
            y = np.empty(shape, np.float32) if out is None else out
            if (type(y) is not np.ndarray or y.dtype != np.float32 or y.shape != shape
                    or not y.flags.c_contiguous or not y.flags.aligned or not y.flags.writeable
                    or not a.flags.aligned or np.shares_memory(a, y)):
                raise ValueError("window buffer")
            fn = self._lib.gtc_neox_windows
            fn.argtypes = [C.c_void_p]*2 + [C.c_size_t]*4 + [C.c_void_p, C.c_size_t]
            fn.restype = C.c_int
            if fn(self._handle, a.ctypes.data, *a.shape, first, count, y.ctypes.data, y.size):
                raise ValueError("window execution rejected")
            return y

    def close(self):
        with self._lock:
            if self._handle:self._lib.gtc_neox_destroy(self._handle);self._handle=None
    def __del__(self):
        if getattr(self,'_handle',None):self.close()
