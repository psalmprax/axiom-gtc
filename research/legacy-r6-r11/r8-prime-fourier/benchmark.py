import json,time,random,cmath,math
import numpy as np
from crt_fourier import CRTPlan,CRTExecutor,CRTProductState,prime_phase,separability_witness

def median_time(fn,reps=7):
    times=[];result=None
    for _ in range(reps):
        t=time.perf_counter();result=fn();times.append(time.perf_counter()-t)
    return float(np.median(times)),result

def main():
    rows=[]
    for n in (105,127,256,315,509,1155,1153,30030):
        r=random.Random(741+n);p=CRTPlan.build(n);t=time.perf_counter();ex=CRTExecutor(p);setup=time.perf_counter()-t
        pairs=[(x,y) for x in range(n) for y in range(n)] if n<400 else [(r.randrange(n),r.randrange(n)) for _ in range(10000)]
        assert all(p.phase_exponent(x,y)==x*y%n for x,y in pairs)
        assert all(p.quadratic_exponent(x,7)==7*x*x%n for x in range(n))
        rng=np.random.default_rng(550+n);a=rng.normal(size=n)+1j*rng.normal(size=n);a/=np.linalg.norm(a)
        ref_time,ref=median_time(lambda:np.fft.fft(a,norm='ortho'))
        crt_time,crt=median_time(lambda:ex.transform(a))
        inv=ex.transform(crt,inverse=True)
        assert np.max(abs(ref-crt))<1e-12 and np.max(abs(inv-a))<1e-12
        chirp=ex.chirp(a,7);expected=a*np.exp(2j*np.pi*((7*np.arange(n,dtype=np.int64)**2)%n)/n)
        assert np.max(abs(chirp-expected))<1e-12
        marked=a*prime_phase(n);marked_err=float(np.max(abs(ex.transform(marked)-np.fft.fft(marked,norm='ortho'))))
        dense=None
        if n<=1155:
            j=np.arange(n);t=time.perf_counter();mat=np.exp(-2j*np.pi*np.outer(j,j)/n)/np.sqrt(n);build=time.perf_counter()-t
            dt,d=median_time(lambda:mat@a)
            t=time.perf_counter();local_bytes=ex.prepare_local_dense();local_build=time.perf_counter()-t
            lt,l=median_time(lambda:ex.transform(a,local_dense=True))
            assert np.max(abs(d-ref))<1e-11 and np.max(abs(l-ref))<1e-11
            dense={'dense_matrix_build_s':build,'dense_matvec_s':dt,'local_dense_total_s':lt,
                   'dense_matrix_bytes':mat.nbytes,'local_dense_matrix_bytes':local_bytes,'local_dense_matrix_build_s':local_build,'dense_error':float(np.max(abs(d-ref))),
                   'local_dense_error':float(np.max(abs(l-ref)))}
        row={'n':n,'prime_power_factors':p.factors,'inverse_weights':p.inverses,'idempotents':p.idempotents,
             'exact_bilinear_pairs':len(pairs),'exact_quadratic_cases':n,'cost':p.cost(),
             'setup_s':setup,'crt_fft_s':crt_time,'numpy_fft_s':ref_time,'fft_max_error':float(np.max(abs(crt-ref))),
             'inverse_max_error':float(np.max(abs(inv-a))),'chirp_max_error':float(np.max(abs(chirp-expected))),
             'prime_oracle_fft_error':marked_err,'prime_oracle_nonseparable_witness':separability_witness(p),
             'crt_index_bytes':ex.indices.nbytes+sum(f.nbytes for f in ex.freq),'input_state_bytes':a.nbytes,
             'dense':dense}
        rows.append(row);print(n,p.factors,'FFT',round(crt_time/ref_time,2),'dense',None if not dense else round(dense['dense_matvec_s']/dense['local_dense_total_s'],2),'nonsep',row['prime_oracle_nonseparable_witness'],flush=True)
    products=[]
    for n in (105,1155,30030,9699690):
        plan=CRTPlan.build(n);rng=np.random.default_rng(591+n);factors=[]
        for m in plan.factors:
            v=rng.normal(size=m)+1j*rng.normal(size=m);factors.append(v/np.linalg.norm(v))
        state=CRTProductState(plan,factors);t=time.perf_counter();output=state.transform()
        r=random.Random(921+n);queries=[r.randrange(n) for _ in range(256)]
        values=[output.amplitude(i) for i in queries];elapsed=time.perf_counter()-t
        if n<=30030:
            full=np.fft.fft(state.materialize(),norm='ortho');err=float(max(abs(full[i]-v) for i,v in zip(queries,values)))
            assert err<1e-12
        else:
            # Independent uniform basis product closed form at these
            # same frequencies; large random product not densely verified.
            u=CRTProductState(plan,[np.eye(1,m,0,dtype=complex).ravel() for m in plan.factors]).transform()
            err=float(max(abs(u.amplitude(i)-1/np.sqrt(n)) for i in queries));assert err<1e-12
            scalar=[]
            for y in queries:
                result=1+0j
                for m,r,v in zip(plan.factors,plan.inverses,factors):
                    b=y%m
                    result*=sum(complex(v[a])*cmath.exp(-2j*math.pi*((r*a*b)%m)/m) for a in range(m))/math.sqrt(m)
                scalar.append(result)
            random_err=float(max(abs(a-b) for a,b in zip(values,scalar)));assert random_err<1e-12
        products.append({'n':n,'factors':plan.factors,'stored_coefficients':state.stored_coefficients,
            'dense_coefficients':n,'ratio':n/state.stored_coefficients,'transform_and_256_queries_s':elapsed,
            'oracle_max_error':err,'random_product_scalar_oracle_max_error':None if n<=30030 else random_err,'oracle':'full dense FFT random product' if n<=30030 else 'independent uniform-output basis-state analytic plus scalar local direct sums for random product; not densely materialized'})
    open('receipt.json','w').write(json.dumps({'scope':'known CRT Fourier factorization, numerical unitary transform and exact modular phase proofs; no prime discovery or physical QFT resource claim','rows':rows,'product_state_rows':products},indent=2)+'\n')
if __name__=='__main__':main()
