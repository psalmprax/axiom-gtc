"""Train, freeze, reload, compress and time a byte-level language model."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import numpy as np
from axiom_gtc.byte_decoder import Decoder,pretrain,loss_grad
from axiom_gtc.native_byte import NativeDecoder
from axiom_gtc.guarded_projection import Evidence,quality

ROOT=Path(__file__).resolve().parents[1]/'docs'


def grade(w,documents):
    reference=Decoder(w)
    try:
        routes=[reference,Decoder(w,packed=True),NativeDecoder(w,packed=False),NativeDecoder(w,packed=True),
                NativeDecoder(w,packed=False,blocked=True),NativeDecoder(w,packed=True,blocked=True)]
    except (RuntimeError,FileNotFoundError):
        return dict(status='unavailable')
    reports=[]
    comparisons={}
    limit=reference.weight_bytes-1
    for name,data in documents.items():
        n=reference.context
        rows=[data[i:i+n+1] for i in range(0,len(data)-n,n+1)][:24]
        if len(set(rows))!=len(rows) or len(rows)<15:
            raise ValueError('insufficient disjoint sequences')
        out=[[] for _ in routes]
        timing=[[] for _ in routes]
        labels=[]
        for i,row in enumerate(rows):
            labels.extend(row[1:])
            for k in [(j+i)%len(routes) for j in range(len(routes))]:
                session=routes[k]
                session.reset()
                start=perf_counter_ns()
                logits=[session.step(t) for t in row[:-1]]
                timing[k].append((perf_counter_ns()-start)/1e6)
                out[k].extend(logits)
        errors=[float(np.max(np.abs(np.asarray(out[k%2])-out[k]))) for k in range(2,len(routes))]
        if max(errors)>2e-4:
            raise ArithmeticError('native and reference logits differ')
        layouts=('per_matrix','fused','blocked')
        for i,left in enumerate(layouts):
            for j,right in enumerate(layouts):
                comparisons[name,left,right]=quality(out[i*2],out[j*2+1],labels)
        for label,a,b in (('per_matrix',0,1),('fused',2,3),('blocked',4,5)):
            agree,delta=quality(out[a],out[b],labels)
            ev=Evidence(('byte-decoder-v1',n),name,tuple(timing[a]),tuple(timing[b]),
                        agree,delta,routes[b].weight_bytes)
            reports.append(dict(route=label,corpus=name,tokens=len(labels),agreement=agree,nll_delta=delta,
                                ratio=float(np.median(np.divide(timing[a],timing[b]))),
                                dense_ms=timing[a],packed_ms=timing[b],max_native_error=errors,
                                passed=ev.passes(limit)))
    # Choose layouts by calibration only. Validate against that dense baseline
    # even when the faster dense layout differs from the packed layout.
    def select(side):
        return min((r for r in reports if r['corpus']==next(iter(documents))),
                   key=lambda r:np.median(r[side+'_ms']))['route']
    dense,candidate=select('dense'),select('packed')
    validation=[]
    for name in documents:
        a,b=[next(r for r in reports if r['corpus']==name and r['route']==key) for key in (dense,candidate)]
        ev=Evidence(('byte-decoder-v1',n),name,tuple(a['dense_ms']),tuple(b['packed_ms']),
                    *comparisons[name,dense,candidate],routes[3].weight_bytes)
        validation.append(dict(corpus=name,ratio=float(np.median(np.divide(ev.dense_ms,ev.candidate_ms))),
                               agreement=ev.agreement,nll_delta=ev.nll_delta,passed=ev.passes(limit)))
    return dict(status='packed' if len(validation)>=3 and all(r['passed'] for r in validation) else 'dense',
                selected_dense=dense,selected_packed=candidate,comparison=validation,
                dense_bytes=reference.weight_bytes,packed_bytes=routes[3].weight_bytes,
                kv_bytes_per_session=reference.kv.nbytes,native_session_bytes=routes[3].session_bytes,
                records=reports)


def run():
    names=['discrimination.md','indexed_planning.md','interval_policy.md',
           'validated_routes.md','packed_decode_resolution.md','optimal_design_packed_network.md']
    docs={name:(ROOT/name).read_bytes() for name in names}
    train=b'\n'.join(docs[name] for name in names[:3])
    start=perf_counter_ns()
    w,loss=pretrain(train)
    training_seconds=(perf_counter_ns()-start)/1e9
    with TemporaryDirectory() as temp:
        path=Path(temp)/'decoder.npz'
        np.savez(path,**w)
        with np.load(path,allow_pickle=False) as archive:
            saved={k:archive[k].copy() for k in archive.files}
        if not all(np.array_equal(w[k],saved[k]) for k in w):
            raise ArithmeticError('checkpoint reload mismatch')
    probe=np.frombuffer(docs[names[-1]][:49*16],dtype=np.uint8).reshape(16,49)
    test_loss=loss_grad(saved,probe)[0]
    return dict(seed=814,steps=len(loss),training_seconds=training_seconds,training_bytes=len(train),
                parameters=sum(a.size for a in saved.values()),training_documents=names[:3],
                calibration=[names[3]],held_out=names[4:],sha256={k:sha256(x).hexdigest() for k,x in docs.items()},
                first20_nll=float(np.mean(loss[:20])),last20_nll=float(np.mean(loss[-20:])),
                held_out_nll=test_loss,**grade(saved,{k:docs[k] for k in names[3:]}))
if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
