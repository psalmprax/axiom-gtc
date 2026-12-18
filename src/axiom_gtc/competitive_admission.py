"""Quality-constrained external runtime comparison on matched prompts."""
import math

def select_competitive(latency,errors,*,min_top1=.95,max_nll_delta=.02):
    if type(latency) is not dict or type(errors) is not dict or not latency or set(latency)!=set(errors) or not math.isfinite(min_top1) or not 0<=min_top1<=1 or not math.isfinite(max_nll_delta) or max_nll_delta<0:raise ValueError('benchmark policy')
    if any(not math.isfinite(t) or t<=0 for t in latency.values()):raise ValueError('latency')
    positions={v['positions'] for v in errors.values()}
    if len(positions)!=1 or any(type(n) is not int or n<1 for n in positions):raise ValueError('unmatched coverage')
    accepted=[];rejected={}
    for k,v in errors.items():
        a,b,d=v['top1_agreement'],v['minimum_prompt_agreement'],v['nll_delta']
        if not all(math.isfinite(x) for x in (a,b,d)) or not 0<=b<=a<=1:raise ValueError('quality receipt')
        if a<min_top1 or b<min_top1 or d>max_nll_delta:rejected[k]='quality_threshold'
        else:accepted.append(k)
    accepted.sort(key=lambda k:(latency[k],k))
    return dict(selected=accepted[0] if accepted else None,admitted=accepted,rejected=rejected,min_top1=min_top1,max_nll_delta=max_nll_delta,positions=next(iter(positions)),scope='matched held-out prompt outputs only')

def confirm_competitive(calibration_latency,calibration_errors,holdout_latency,holdout_errors,*,min_top1=.95,max_nll_delta=.02):
    """Select on calibration, confirm the fixed choice on holdout.

    A rejected holdout selection is never replaced with the holdout winner.
    """
    if set(calibration_latency)!=set(holdout_latency):raise ValueError('unmatched routes')
    a=select_competitive(calibration_latency,calibration_errors,min_top1=min_top1,max_nll_delta=max_nll_delta)
    b=select_competitive(holdout_latency,holdout_errors,min_top1=min_top1,max_nll_delta=max_nll_delta)
    chosen=a['selected'];ok=chosen is not None and chosen in b['admitted']
    return dict(calibration_selected=chosen,confirmed_route=chosen if ok else None,holdout_admitted=b['admitted'],holdout_rejected=b['rejected'],calibration_positions=a['positions'],holdout_positions=b['positions'],holdout_median_ns=holdout_latency.get(chosen),scope='fixed calibration choice independently checked on disjoint holdout; no reselection')


def compare_confirmed_latency(confirmation,holdout_samples,*,baseline='onnx_fp32'):
    """Report held-out performance of the fixed, quality-confirmed choice.

    Samples are per-prompt sequences of timings in the same prompt order.
    No holdout winner selection, and no faster-than-baseline claim based
    solely on a successful numerical-quality confirmation. The paired gate
    also requires a practical effect: at least 1.05x paired median speedup.
    """
    import statistics
    if type(confirmation) is not dict or type(holdout_samples) is not dict or baseline not in holdout_samples:raise ValueError('latency evidence domain')
    def checked(samples):
        if not isinstance(samples,(tuple,list)) or not samples:raise ValueError('prompt latency sample')
        if any(not isinstance(row,(tuple,list)) or not row for row in samples):raise ValueError('prompt latency sample')
        if any(type(t) not in (int,float) or not math.isfinite(t) or t<=0 for row in samples for t in row):raise ValueError('invalid latency')
        return samples
    ref=checked(holdout_samples[baseline]);shape=tuple(map(len,ref))
    if not 2<=len(ref)<=128:raise ValueError('2..128 holdout prompts required')
    for samples in holdout_samples.values():
        if tuple(map(len,checked(samples)))!=shape:raise ValueError('unmatched latency coverage')
    chosen=confirmation['confirmed_route']
    result=dict(baseline=baseline,route=chosen,paired_median_speedup=None,paired_prompt_wins=None,paired_prompt_sign_p_value=None,paired_prompt_gate_passed=False,paired_prompt_min_speedup=1.05,holdout_prompts=len(ref),samples_per_route=sum(shape),quality_confirmed=chosen is not None,baseline_quality_admitted=baseline in confirmation['holdout_admitted'],median_speedup=None,p95_speedup=None,prompt_wins=None,median_and_tail_faster=False)
    if chosen is None:return result
    if chosen!=confirmation['calibration_selected'] or chosen not in confirmation['holdout_admitted'] or chosen not in holdout_samples:raise ValueError('unconfirmed latency route')
    src=holdout_samples[chosen]
    def metrics(samples):
        flat=sorted(t for row in samples for t in row)
        return statistics.median(flat),flat[math.ceil(.95*len(flat))-1]
    a,b=metrics(ref);c,d=metrics(src)
    # Repeats within one prompt are not independent trials. Compare the
    # matched rounds and count one win per prompt; ties are not wins.
    effects=[statistics.median(y/x for x,y in zip(a,b,strict=True))
             for a,b in zip(src,ref,strict=True)]
    if not all(math.isfinite(effect) and effect>0 for effect in effects):raise ValueError('invalid paired ratio')
    paired_effect=statistics.median(effects)
    wins=sum(effect>1 for effect in effects)
    n=len(effects)
    one_sided=math.fsum(math.ldexp(math.comb(n,k),-n)
                        for k in range(wins,n+1))
    admissible=chosen!=baseline and baseline in confirmation['holdout_admitted']
    faster=admissible and c<a and d<b
    result.update(median_speedup=a/c,p95_speedup=b/d,
                  prompt_wins=sum(statistics.median(x)<statistics.median(y)
                                  for x,y in zip(src,ref,strict=True)),
                  median_and_tail_faster=faster,
                  paired_median_speedup=paired_effect,
                  paired_prompt_wins=wins,
                  paired_prompt_sign_p_value=one_sided,
                  paired_prompt_gate_passed=faster and paired_effect>=1.05 and one_sided<=.05,
                  paired_prompt_gate_scope='conditional on independent prompt signs; descriptive for each workload, not cross-machine or multiple-workload evidence')
    return result


def native_confirmation(cal_latency, cal_quality, hold_latency, hold_quality, samples):
    """Freeze a native choice on calibration. Compare to every admitted external route."""
    policy = dict(min_top1=.98, max_nll_delta=.005)
    if set(samples) != set(cal_latency) or set(hold_latency) != set(cal_latency):
        raise ValueError("unmatched competitive evidence")
    calibration = select_competitive(cal_latency, cal_quality, **policy)
    holdout = select_competitive(hold_latency, hold_quality, **policy)
    choice = next((k for k in calibration['admitted'] if k.startswith('native_')), None)
    fixed = dict(calibration_selected=choice,
                 confirmed_route=choice if choice in holdout['admitted'] else None,
                 holdout_admitted=holdout['admitted'])
    comparisons = {k:compare_confirmed_latency(fixed,samples,baseline=k)
                   for k in samples if not k.startswith('native_')}
    eligible = [r for r in comparisons.values() if r['baseline_quality_admitted']]
    return dict(**fixed, **policy, comparisons=comparisons,
                faster_than_all_admitted=bool(eligible) and
                all(r['paired_prompt_gate_passed'] for r in eligible))
