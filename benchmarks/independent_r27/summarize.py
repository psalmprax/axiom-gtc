"""Aggregate raw per-call receipts; no performance admission threshold."""
import collections,csv,json,statistics,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text());g=collections.defaultdict(list)
for x in r['results']:g[x['case'],x['method']].append(x)
rows=[]
for (case,method),a in g.items():
    all_ns=[x for q in a for x in q['warm_samples_ns']];cpu=[x for q in a for x in q['warm_cpu_samples_ns']]
    med=lambda key:statistics.median(q[key] for q in a)
    lanes=next(f['lanes'] for f in r['fixtures'] if f['case']==case)
    rows.append(dict(case=case,method=method,rounds=len(a),warm_median_us=statistics.median(all_ns)/1e3,warm_p95_us=sorted(all_ns)[int((len(all_ns)-1)*.95+.999999)]/1e3,warm_cpu_median_us=statistics.median(cpu)/1e3,round_median_min_us=min(q['warm_median_ns'] for q in a)/1e3,round_median_max_us=max(q['warm_median_ns'] for q in a)/1e3,throughput_vectors_s=lanes*len(all_ns)*1e9/sum(all_ns),startup_median_ms=med('startup_ns')/1e6,setup_median_ms=med('setup_ns')/1e6,first_call_median_us=med('first_ns')/1e3,peak_process_rss_kib=max(q['process_peak_rss_kib'] for q in a),prepared_rss_kib=statistics.median(q['rss_prepared_kib']['VmRSS'] for q in a),payload_bytes=a[0]['retained_payload_bytes'],index_array_bytes=a[0]['coordinate_bytes'],verified_calls=sum(q['verified_calls'] for q in a),max_abs_error=max(q['max_abs_error'] for q in a)))
with open(sys.argv[2],'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
