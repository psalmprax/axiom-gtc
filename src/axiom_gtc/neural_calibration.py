"""Explicit shape-specific calibration of two equivalent INT4 plans."""
import random,statistics,time
from .neural_parity import Packed4
from .prepared_neural import PreparedLinear

def calibrate_int4(backend,library,weights,in_features,training,holdout,*,rounds=7,zero_point=0,prefer_memory=False):
    """Return one owned plan plus evidence; caller must close it.

    Both plans derive from identical weights. Warmed timings only;
    measured profile is valid for this workload shape and host.
    """
    import numpy as np
    if type(rounds) is not int or not 3<=rounds<=9 or type(prefer_memory) is not bool or any(type(t) is not np.ndarray or t.dtype!=np.int8 or t.ndim!=2 for t in (training,holdout)) or training.shape!=holdout.shape or np.array_equal(training,holdout):raise ValueError('require distinct matched calibration inputs')
    packed=Packed4(library,weights,in_features);expanded=None
    try:
        expanded=PreparedLinear(backend,weights,bits=4,in_features=in_features)
        rng=random.Random(631)
        def measure(x):
            ref=expanded.apply(x,zero_point=zero_point)
            if not np.array_equal(ref,packed.apply(x,zero_point=zero_point)):raise ArithmeticError('calibration mismatch')
            times=[[],[]]
            for _ in range(rounds):
                order=[0,1];rng.shuffle(order)
                for j in order:
                    t=time.perf_counter_ns();y=(expanded,packed)[j].apply(x,zero_point=zero_point);times[j].append(time.perf_counter_ns()-t)
                    if not np.array_equal(y,ref):raise ArithmeticError('calibration mismatch')
            return tuple(statistics.median(v) for v in times)
        a,b=measure(training),measure(holdout)
        chosen=1 if (prefer_memory or (a[1]<=.9*a[0] and b[1]<=.9*b[0])) else 0
        if chosen:expanded.close();return packed,{'route':'packed','train_ns':a,'holdout_ns':b,'shape':training.shape,'memory_preference':prefer_memory}
        packed.close();return expanded,{'route':'expanded','train_ns':a,'holdout_ns':b,'shape':training.shape,'memory_preference':prefer_memory}
    except BaseException:
        packed.close()
        if expanded is not None:expanded.close()
        raise
