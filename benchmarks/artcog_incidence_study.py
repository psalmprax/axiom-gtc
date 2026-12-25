import json
import statistics
import time
import numpy as np
from benchmarks.artcog_incidence import incidence_exact
def dense_reference(values, d, chunk=64):
    x = np.asarray(values, dtype=np.int64)
    coords = np.array(np.unravel_index(np.arange(len(x)), (5,)*d)).T
    return np.concatenate([((coords[i:i+chunk] @ coords.T) % 5 == 0) @ x
                           for i in range(0, len(x), chunk)])


def projective_reference(values, d, chunk=64):
    """Direct exact sums with one representative per scalar-equivalent row."""
    x = np.asarray(values, dtype=np.int64)
    coords = np.array(np.unravel_index(np.arange(len(x)), (5,)*d)).T
    first = np.argmax(coords != 0, axis=1)
    lead = coords[np.arange(len(x)), first]
    inverses = np.array([0, 1, 3, 2, 4], dtype=np.int64)
    normalized = (coords * inverses[lead, None]) % 5
    reps, inverse = np.unique(normalized, axis=0, return_inverse=True)
    y = np.concatenate([((reps[i:i+chunk] @ coords.T) % 5 == 0) @ x
                        for i in range(0, len(reps), chunk)])
    return y[inverse]


def study():
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(2512);rows=[]
    with threadpool_limits(limits=1):
        for d in (2,3,4,5,6):
            n=5**d
            for magnitude in (1,1000):
                x=rng.integers(-magnitude,magnitude+1,n)
                refs=dense_reference(x,d)
                np.testing.assert_array_equal(incidence_exact(x,d),refs)
                times={"structured_ms":[],"dense_ms":[],"projective_ms":[]}
                arms=[("structured_ms",incidence_exact),("dense_ms",dense_reference),("projective_ms",projective_reference)]
                for r in range(5 if d<6 else 3):
                    for key,fn in arms[r%3:]+arms[:r%3]:
                        t=time.perf_counter_ns();y=fn(x,d);elapsed=time.perf_counter_ns()-t
                        np.testing.assert_array_equal(y,refs)
                        times[key].append(elapsed/1e6)
                row={"d":d,"n":n,"magnitude":magnitude,"abs_bound":sum(abs(int(v)) for v in x),**times}
                row["median_speedup"]=statistics.median(times["dense_ms"])/statistics.median(times["structured_ms"])
                row["median_speedup_vs_projective"]=statistics.median(times["projective_ms"])/statistics.median(times["structured_ms"])
                rows.append(row)
    return rows

if __name__=="__main__":
    print(json.dumps({"mode":"local_structured_integer_matvec","rows":study()},indent=2))
