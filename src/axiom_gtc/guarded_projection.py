"""Experimental row-selective INT8 projection. Keep the dense route for fallback."""
from dataclasses import dataclass
import numpy as np


def quality(reference, candidate, labels):
    """Compute actual token agreement and change in mean negative log likelihood."""
    a, b = [np.asarray(y, dtype=np.float64) for y in (reference, candidate)]
    ids = np.asarray(labels)
    if (a.ndim != 2 or not a.size or b.shape != a.shape or ids.shape != (len(a),)
            or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids >= a.shape[1]).any()
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('invalid comparison')
    def nll(y):
        z = y-y.max(axis=1, keepdims=True)
        return np.log(np.exp(z).sum(axis=1))-z[np.arange(len(y)), ids]
    return float((a.argmax(1) == b.argmax(1)).mean()), float((nll(b)-nll(a)).mean())


@dataclass(frozen=True)
class Evidence:
    workload: tuple
    corpus: str
    dense_ms: tuple
    candidate_ms: tuple
    agreement: float
    nll_delta: float
    peak_bytes: int

    def passes(self, limit):
        a, b = np.asarray(self.dense_ms, float), np.asarray(self.candidate_ms, float)
        if (a.ndim != 1 or a.size < 15 or a.shape != b.shape or not np.isfinite([a, b]).all()
                or min(a.min(), b.min()) <= 0 or not self.corpus or not np.isfinite(self.nll_delta)
                or type(self.peak_bytes) is not int or not 0 < self.peak_bytes <= limit):
            return False
        return bool(.98 <= self.agreement <= 1 and self.nll_delta <= .005 and
                    np.median(a/b) >= 1.25 and np.percentile(b, 95) <= np.percentile(a, 95))


def admitted(workload, records, *, memory_limit):
    """Every supplied corpus for this configuration must pass independently."""
    samples = [e for e in records if e.workload == workload]
    return (len({s.corpus for s in samples}) >= 2 and
            all(s.passes(memory_limit) for s in samples))


class GuardedProjection:
    """CPU NumPy reference. Candidate repair is local to the last output matrix.

    Error is bounded in real arithmetic using the row L1 residual and input
    infinity norm. Empirical gates cover execution rounding. No device claim.
    """
    def __init__(self, weights, *, atol=.0025):
        w = np.array(weights, dtype=np.float32, order='C', copy=True)
        if (w.ndim != 2 or not w.size or not np.isfinite(w).all()
                or not np.isfinite(atol) or not 0 <= atol <= .0025):
            raise ValueError('invalid weights or tolerance')
        w.flags.writeable = False
        self.w = w
        self.atol = atol
        scale = np.maximum(abs(w).max(1)/127, np.finfo(np.float32).tiny)
        self.scale = scale
        self.q = np.rint(w/scale[:, None]).clip(-127, 127).astype(np.int8)
        self.error = np.abs(w.astype(float)-self.q*scale.astype(float)[:, None]).sum(1)
        for a in (self.q, self.scale, self.error):
            a.flags.writeable = False

    def inputs(self, x):
        x = np.asarray(x)
        if (x.ndim != 2 or not x.size or x.shape[1] != self.w.shape[1]
                or x.dtype != np.float32 or not np.isfinite(x).all()):
            raise ValueError('expected finite float32 activations')
        return x

    def candidate(self, x):
        x = self.inputs(x)
        # Re-evaluate only unsafe logits, then repair rows where rounding
        # and quantization could exchange the largest and second largest.
        bound = np.max(abs(x), axis=1).astype(float)[:, None]*self.error
        bad = bound > self.atol
        if np.count_nonzero(bad)*2 > bad.size:
            return x @ self.w.T, bad.size
        out = (x @ self.q.T)*self.scale
        rows, cols = np.nonzero(bad)
        for start in range(0, len(rows), 256):
            i, j = rows[start:start+256], cols[start:start+256]
            out[i, j] = np.einsum('ij,ij->i', x[i], self.w[j])
        if out.shape[1] > 1:
            top = np.partition(out, -2, axis=1)[:, -2:]
            close = top[:, 1]-top[:, 0] <= 2*self.atol
            out[close] = x[close] @ self.w.T
            bad[close] = True
        if not np.isfinite(out).all():
            raise ArithmeticError('nonfinite projection')
        return out, int(bad.sum())

    def apply(self, x, records, *, memory_limit):
        x = self.inputs(x)
        if not admitted(self.workload(x), records, memory_limit=memory_limit):
            return x @ self.w.T, 'dense'
        return self.candidate(x)[0], 'guarded'

    def workload(self, x):
        from hashlib import sha256
        return ('numpy-cpu-v1', sha256(self.w.tobytes()).hexdigest(), self.w.shape,
                x.shape, x.dtype.str, self.atol)
