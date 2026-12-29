"""Named official-ABI KMB generic oracle; selected and unselected tests.

Original verifier sampling/register validation and simulator are used. The
selected full-weight panel is not official acceptance, and the unselected
diagnostic is deliberately not filtered. No submission takes place.
"""
import argparse,json,hashlib,time,sys,importlib.util
from pathlib import Path
import numpy as np
import kickmix as km
from axiom_gtc.r45_projective import Emitter,F
from axiom_gtc.r46_kickmix_bridge import Bridge,export_kmb
from axiom_gtc.r49_integrated_normalizer import decoder
from scripts.benchmark_r49_integrated_normalizer import panel

def verifier(path):
 spec=importlib.util.spec_from_file_location('r49_original_verifier',path)
 module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
 return module

def write_named(path,gates,width,m,policy='memo'):
 b=Bridge(width,policy,64);h=hashlib.sha256()
 with path.open('wb') as f:
  for i in range(2*m):
   for j in range(12):
    l=f'APPEND_TO_REGISTER q{12*i+j} r{i}\n'.encode();f.write(l);h.update(l)
   l=f'REGISTER r{i} "S{i}"\n'.encode();f.write(l);h.update(l)
  for j in range(4095):
   for k in range(12):
    l=f'APPEND_TO_REGISTER b{b.offset+12*j+k} r{2*m+j}\n'.encode();f.write(l);h.update(l)
   l=f'REGISTER r{2*m+j} "E{j}"\n'.encode();f.write(l);h.update(l)
  for line in b.lower(gates):
   l=(line+'\n').encode();f.write(l);h.update(l)
 return {**b.receipt(),'kmx_sha256':h.hexdigest()}

def replay(c,V,spec,S,M,want,seed):
 q,b,anc=V.validate_registers(c,spec)
 qa,ba=km.array(q),km.array(b)
 sim=km.Simulator(batch_size=len(S),seed=seed,debug_print=False,counting_operations=True);sim.use_same_registers_as(c)
 init=V.to_bits(S,12);masks=V.to_bits(M,12)
 sim.write_across_shots(qa,init);sim.write_across_shots(ba,masks)
 t=time.monotonic();sim.do(c)
 v=sim.read_across_shots(qa)^init;junk=sim.read_across_shots(anc)
 ve=v.any(axis=0)|junk.any(axis=0);pe=(sim.read_phase_flipped_across_shots()^want)&~ve
 assert np.array_equal(sim.read_across_shots(ba),masks)
 return dict(shots=len(S),value_errors=int(ve.sum()),phase_errors=int(pe.sum()),runtime_masks_preserved=True,active_toffoli_like=int(sim.operation_statistics().num_toffoli_like),seconds=time.monotonic()-t)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('official_verifier',type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 V=verifier(args.official_verifier);spec=V.ProblemSpecDQI.benchmark_instance(num_shots=64)
 assert np.array_equal(V.FieldTables(km.GF2Field(12)).antilog,np.array(F.anti[:4095]))
 xs,want,cb,meta=panel(35);S=np.array([[x>>(12*i)&4095 for i in range(70)] for x in xs],dtype=np.int64)
 M=np.array([[sum(((cb[12*j+k]>>i)&1)<<k for k in range(12)) for j in range(4095)] for i in range(64)],dtype=np.int64)
 W=np.array([(want>>i)&1 for i in range(64)],dtype=bool)
 b=Emitter();b.cbit=4095*12
 path=args.out/'r49-generic-named.kmx';kmb=args.out/'r49-generic-named.kmb'
 t=time.monotonic();info=write_named(path,decoder(35,b),889,35);print('emitted',info['native_instructions'],time.monotonic()-t,flush=True)
 c,actual=export_kmb(path,kmb);del c
 assert info['native_instructions']==actual['native_instructions']
 c=km.Circuit.from_file(str(kmb),format='kmb');V.validate_registers(c,spec)
 selected=replay(c,V,spec,S,M,W,494622);assert selected['value_errors']==selected['phase_errors']==0
 print('selected',selected,flush=True)
 tables=V.FieldTables(km.GF2Field(12));rng=np.random.default_rng(494624)
 X,Y,P=V.sample_shots(spec,tables,rng,256)
 unselected=replay(c,V,spec,X,Y,P,494625)
 print('unselected',unselected,flush=True)
 d=dict(scope='complete generic full-weight rational oracle named S/E contract; selected 64 and unfiltered 256 official-distribution diagnostic; not competition acceptance or complete exceptional route',selected=selected,unselected=unselected,field_table_matches=True,registers=c.num_registers,**info,**{'official_'+k:v for k,v in actual.items()},panel_seed=meta['seed'],panel_attempts=meta['attempts'],panel_refused=meta['refused'],kickmix_sha256=hashlib.sha256(Path(km.__file__).read_bytes()).hexdigest())
 Path('benchmarks/r49/official-named-generic.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
