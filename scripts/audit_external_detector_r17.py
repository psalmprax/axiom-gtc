"""Independently replay detector-column construction against physical circuits."""
import json
from pathlib import Path
from random import Random
from benchmark_external_qec_bposd_r17 import setup,axis_view
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.streamed_information_qec import quotient,project

def main():
    arms=['bb72-native','bb72-streamed','bb144-native','r15','parallel-distance-28-basis','parallel-distance-52-basis','parallel-distance-64-full','parallel-risk-28-basis','parallel-shear8-28-basis','parallel-shear8-52-basis','parallel-shear8-64-full']
    result={}
    for arm in arms:
        s,response=setup(arm);c=s.code;es=event_signatures(s);rng=Random(170291)
        count=0
        for axis in ('X','Z'):
            pos,logical,syn=axis_view(s,response,axis);w=len(pos)
            # Every case contains up to three independent physical faults,
            # and one actual terminal data readout flip.
            for i in range(128):
                rounds=3;selected=[rng.choice(es) for _ in range(rounds)]
                x=z=previous=observed=expected=lv=0
                for t,e in enumerate(selected):
                    a=s.execute(x,z,{e.location:e.pauli});x,z=a.x,a.z
                    h=project(a.history,pos);observed|=(h^previous)<<(t*w);previous=h
                    v=project(e.history,pos);g=syn(e.joint)^v
                    expected^=(v<<(t*w))|(g<<((t+1)*w));lv^=logical(e.joint)
                q=rng.randrange(c.n);jread=quotient(c,1<<q,0) if axis=='X' else quotient(c,0,1<<q)
                j=quotient(c,x,z)^jread
                observed|=(syn(j)^previous)<<(rounds*w)
                expected^=syn(jread)<<(rounds*w);lv^=logical(jread)
                assert observed==expected and logical(j)==lv
                count+=1
        result[arm]={'three_fault_terminal_readout_replays':count,'passed':True}
        print(arm,count,flush=True)
    (Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r17-external-qec/detector-audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
