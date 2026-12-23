"""Constrained selection on comparable measurements. Never infer energy."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelReceipt:
    name: str
    identity: tuple
    prefill_ms: float
    decode_ms: float
    peak_bytes: int
    nll_delta: float
    top1: float
    joules: float | None = None
    corpus_seconds: float | None = None


def select_model(records, *, max_nll_delta, min_top1, max_peak_bytes,
                 max_joules=None, workload="balanced"):
    """Use equal relative weights for balanced selection, or minimise one cost.

    Keep all nondominated candidates. Missing corpus measurements are allowed
    only for a complete fixture-only comparison.
    """
    def finite(x):
        return type(x) in (float, int) and math.isfinite(x)

    if (type(records) is not tuple or not 1 <= len(records) <= 64
            or workload not in ("balanced", "decode", "prefill", "corpus", "memory")
            or not finite(max_nll_delta) or max_nll_delta < 0
            or not finite(min_top1) or not 0 <= min_top1 <= 1
            or type(max_peak_bytes) is not int or max_peak_bytes <= 0
            or max_joules is not None and (not finite(max_joules) or max_joules <= 0)):
        raise ValueError("model resource policy")
    for x in records:
        if (type(x) is not ModelReceipt or type(x.name) is not str or not x.name
                or type(x.identity) is not tuple or not x.identity
                or not all(map(finite, (x.prefill_ms, x.decode_ms, x.nll_delta, x.top1)))
                or min(x.prefill_ms, x.decode_ms) <= 0 or not 0 <= x.top1 <= 1
                or type(x.peak_bytes) is not int or x.peak_bytes <= 0
                or x.joules is not None and (not finite(x.joules) or x.joules < 0)
                or x.corpus_seconds is not None and
                (not finite(x.corpus_seconds) or x.corpus_seconds <= 0)):
            raise ValueError("model evidence")
    corpus = records[0].corpus_seconds is not None
    if (len({x.name for x in records}) != len(records)
            or any(x.identity != records[0].identity or
                   (x.corpus_seconds is not None) != corpus for x in records)
            or workload == "corpus" and not corpus):
        raise ValueError("unmatched evidence")
    admitted = [x for x in records if x.nll_delta <= max_nll_delta and
                x.top1 >= min_top1 and x.peak_bytes <= max_peak_bytes and
                (max_joules is None or x.joules is not None and x.joules <= max_joules)]

    def costs(x):
        return dict(prefill=x.prefill_ms, decode=x.decode_ms, memory=x.peak_bytes,
                    **({"corpus": x.corpus_seconds} if corpus else {}))

    def objective(x):
        return (*costs(x).values(), x.nll_delta, 1-x.top1,
                x.joules if max_joules is not None else 0)

    def dominates(x, y):
        a, b = objective(x), objective(y)
        return a != b and all(i <= j for i, j in zip(a, b))

    def key(x):
        c = costs(x)
        # Minimising the sum of logs is equivalent to minimising the geometric
        # mean of costs normalised by any fixed per-metric reference.
        joint = math.fsum(map(math.log, c.values()))
        return (joint if workload == "balanced" else c[workload], joint, x.name)

    front = tuple(sorted((x for x in admitted if not any(
        dominates(y, x) for y in admitted)), key=key))
    return front, dict(admitted=tuple(x.name for x in admitted),
                       rejected=tuple(x.name for x in records if x not in admitted),
                       selected=front[0].name if front else None,
                       energy_constrained=max_joules is not None,
                       energy_available=tuple(x.name for x in records if x.joules is not None),
                       selection_policy=workload, measured_costs=tuple(costs(records[0])))


def select_for_mix(records, *, prefills, decodes, corpora, memory_ms_per_gib,
                   max_peak_bytes, max_nll_delta=.005, min_top1=.98):
    """Price a specified number of measured calls and one resident peak.

    Each corpus unit is an entire matched receipt. Durations are estimates
    from individual service times, excluding queuing and model switching.
    """
    counts = (prefills,decodes,corpora)
    if (any(type(n) is not int or not 0 <= n <= 10**9 for n in counts)
            or not any(counts) or type(memory_ms_per_gib) not in (int,float)
            or not 0 <= memory_ms_per_gib <= 1e15):
        raise ValueError('workload mix')
    front, report = select_model(records,max_nll_delta=max_nll_delta,min_top1=min_top1,
                                 max_peak_bytes=max_peak_bytes,
                                 workload='corpus' if corpora else 'balanced')
    scores = {}
    for row in front:
        service = (row.prefill_ms*prefills + row.decode_ms*decodes
                   + (row.corpus_seconds or 0.)*1000*corpora)
        penalty = row.peak_bytes/2**30*memory_ms_per_gib
        score = service+penalty
        if not math.isfinite(score):
            raise ValueError('workload cost overflow')
        scores[row.name] = dict(service_ms=service,peak_cost_ms=penalty,total_ms=score)
    ranked = tuple(sorted(front,key=lambda x:(scores[x.name]['total_ms'],x.peak_bytes,x.name)))
    report.update(selection_policy='mix',selected=ranked[0].name if ranked else None,
                  workload_counts=dict(prefills=prefills,decodes=decodes,corpora=corpora),
                  memory_ms_per_gib=memory_ms_per_gib,frontier_costs=scores)
    return ranked,report
