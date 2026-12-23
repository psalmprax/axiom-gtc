"""Checked fused scoring with reusable result storage."""
import ctypes as C
import numpy as np
from threading import Lock


class CorpusScorer:
    def __init__(self, library, rows, threads=2):
        if type(rows) is not int or not 1 <= rows <= 16384 or type(threads) is not int or not 1<=threads<=8:
            raise ValueError('score budget')
        self.loss = np.empty(rows,np.float64)
        self.predictions = np.empty(rows,np.int64)
        self.lock = Lock()
        self.threads = threads
        self.fn = C.CDLL(str(library)).gtc_corpus_score
        self.fn.argtypes = [C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
        self.fn.restype = C.c_int

    def __call__(self, logits, targets):
        x,y = np.asarray(logits),np.asarray(targets)
        if (x.dtype != np.float32 or y.dtype != np.int64 or x.ndim < 2 or x.shape[:-1]!=y.shape
                or x.size>20_000_000 or y.size>len(self.loss) or not y.size):
            raise ValueError('score shape')
        x = np.require(x,requirements=['C','A'])
        y = np.require(y,requirements=['C','A'])
        with self.lock:
            if self.fn(x.ctypes.data,y.size,x.shape[-1],y.ctypes.data,self.predictions.ctypes.data,
                   self.loss.ctypes.data,self.threads):
                raise ValueError('invalid corpus evidence')
            return float(self.loss[:y.size].sum()),self.predictions[:y.size].tolist()
