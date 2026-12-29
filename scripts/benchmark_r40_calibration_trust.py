"""Non-destructive proof-gradient calibration with dual-domain trust guard."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r40_proof_gradient import probability_kernel,kernel_vjp,dag_nll_gradient
from axiom_gtc.r38_dependency_geometry import verify_values,ripple_word
from benchmark_r40_proof_gradient import model_logits
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays
from benchmark_r37_stem_learned_composition import primitive_rows,primitive_inputs

def calibrate(z,p):
    z=z.reshape(6,8,8,3);s=p[:6];b=p[6:].reshape(6,3)
    return probability_kernel(np.exp(s[:,None,None,None])*z+b[:,None,None,:])
def vjp(z,p,d):
    z=z.reshape(6,8,8,3);d=d.reshape(6,8,8,3)
    return np.concatenate(((d*z*np.exp(p[:6,None,None,None])).sum((1,2,3)),d.sum((1,2)).ravel()))
def run(z,train,vals,hold,mode,seed,out):
    y=arrays(primitive_rows())[1][:,-1]-1;rng=np.random.default_rng(seed);par=np.zeros(24);q,k=calibrate(z,par)
    best=[assess(v,k) for v in vals];initial=[x.copy() for x in best];audit=[];idx=[];accepted=0;conflicts=0;start=time.perf_counter()
    for block in range(6):
        saved=par.copy();steps=[]
        for _ in range(4):
            q,k=calibrate(z,par);primitive=(q.ravel()-y)/len(y);ids=rng.choice(len(train),6,replace=False);loss=0.;gk=np.zeros_like(k);weight=0.;chosen=[]
            for j in ids:
                e,xx=train[j];ix=rng.choice(len(xx),8,replace=False);xs=xx[ix];t=verify_values(e,xs);assert np.array_equal(t,ripple_word(e,xs))
                _,_,p=dag_nll_gradient(e,xs,t,k);bad=p.argmax(1)!=t
                for flag,w in ((bad,1.),(~bad,.1)):
                    if flag.any():
                        l,g,_=dag_nll_gradient(e,xs[flag],t[flag],k);loss+=w*l;gk+=w*g;weight+=w*sum(flag)
                chosen.append([int(j),ix.tolist()])
            idx.append(chosen)
            gp=vjp(z,par,primitive);gq=vjp(z,par,kernel_vjp(q,k,gk/weight));cross=float(gp@gq);p2=float(gp@gp);alpha=max(0.,-cross/max(p2,1e-30));conflicts+=int(cross<0)
            combined=gq+(alpha+.25)*gp;cert=float(gp@combined);assert cert>=.25*p2-1e-10
            grad=gp if mode=='primitive' else combined;par=np.clip(par-.025*grad/max(1.,np.linalg.norm(grad)),-.5,.5)
            steps.append({'proof_nll':loss/weight,'conflict_dot':cross,'certificate_dot':cert,'alpha':alpha})
        q,k=calibrate(z,par);candidate=[assess(v,k) for v in vals]
        admit=all(a['word_hits']>=b['word_hits'] and a['nll']<=b['nll']+1e-12 for a,b in zip(candidate,best)) and any(a['word_hits']>b['word_hits'] or a['nll']<b['nll']-1e-12 for a,b in zip(candidate,best))
        if admit:best=candidate;accepted+=4
        else:par=saved
        audit.append({'block':block,'accepted':bool(admit),'candidate':candidate,'retained':best.copy(),'steps':steps})
    q,k=calibrate(z,par);after=assess(hold,k);q0,k0=calibrate(z,np.zeros(24));before=assess(hold,k0)
    np.savez_compressed(out,parameters=par);assert np.array_equal(np.load(out)['parameters'],par)
    return {'mode':mode,'weights_file':out.name,'weights_sha256':sha(out),'kernel_sha256':hashlib.sha256(k.astype('<f8').tobytes()).hexdigest(),'parameters':par.tolist(),'sample_sha256':hashlib.sha256(json.dumps(idx,separators=(',',':')).encode()).hexdigest(),
            'attempted_updates':24,'accepted_updates':accepted,'gradient_conflicts':conflicts,'validation_initial':initial,'validation_final':best,'before':before,'after':after,'audit':audit,'elapsed':time.perf_counter()-start}
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw=generate(40009);train=[r for i,r in enumerate(raw) if i%8<6];v1=[r for i,r in enumerate(raw) if i%8>=6];v2=[r for i,r in enumerate(generate(40010,True)) if i%8<2];hold=generate(40008,True)
    ss=[{e for e,x in r} for r in (train,v1,v2,hold)];assert all(not a&b for i,a in enumerate(ss) for b in ss[i+1:])
    result={'train_sha256':dh(train),'val_sha256':[dh(v1),dh(v2)],'holdout_sha256':dh(hold),'panels':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0];prior=json.loads((ROOT/'benchmarks/r39_stem'/f'guarded-{i}.json').read_text())['panels'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            p=next(x for x in prior['arms'] if x['arm']==arm['arm']);ref=next(m for m in p['modes'] if m['mode']=='uniform');w=ROOT/'benchmarks/r39_stem'/ref['weights_file'];assert sha(w)==ref['weights_sha256']
            base=from_common(master['rows'][i],arm['arm'],r['discovery'])[0];base.w=dict(np.load(w,allow_pickle=False));z=model_logits(base,primitive_inputs());rr={'arm':arm['arm'],'source_sha256':sha(w),'modes':[]};panel['arms'].append(rr)
            for mode in ('primitive','proof'):
                res=run(z,train,[v1,v2],hold,mode,40090+i,a.out/f'calibration-trust-panel{i}-{arm["arm"]}-{mode}.npz');rr['modes'].append(res)
                print(i,arm['arm'],mode,res['accepted_updates'],res['gradient_conflicts'],res['before']['word_accuracy'],res['after']['word_accuracy'],res['before']['nll'],res['after']['nll'],res['elapsed'],flush=True)
                (a.out/f'calibration-trust-{a.panels.replace(",","-")}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
