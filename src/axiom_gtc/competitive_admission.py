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
