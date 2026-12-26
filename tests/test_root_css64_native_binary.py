"""Cross-check candidate-specific native ELF against generic Python root CSS sector."""
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import unittest
import numpy as np
from axiom_gtc.css_code_sector import CSSCodeSector,LowWeightCSSDecoder
from axiom_gtc.root_css64 import root64_code,SOURCE_ROOT_APEDP_COMMIT,SOURCE_ROOT_FAMILY_SHA256,SOURCE_ROOT_TIGHTENING_SHA256

ROOT=Path(__file__).resolve().parents[1]
BIN=ROOT/'native/root-css64/bin/linux-x86_64/root-css64'
MANIFEST=ROOT/'native/root-css64/binary-manifest.json'
LINUX=platform.system()=='Linux' and platform.machine()=='x86_64'


def run(lines,expected_code=0):
    p=subprocess.run([str(BIN)],input='\n'.join(lines)+'\n',text=True,capture_output=True,timeout=30)
    if p.returncode!=expected_code:raise AssertionError((p.returncode,p.stdout[-1000:],p.stderr))
    return p.stdout.splitlines()


def get(state):
    return (state.state[0],state.state[1],state.x,state.z,state.sign)


@unittest.skipUnless(LINUX,'committed binary targets Linux x86_64')
class RootNativeCSS64Tests(unittest.TestCase):
    def test_artifact_integrity_and_info(self):
        manifest=json.loads(MANIFEST.read_text())
        self.assertEqual(BIN.read_bytes()[:4],b'\x7fELF')
        self.assertEqual(BIN.stat().st_size,manifest['binary_size_bytes'])
        self.assertTrue(BIN.stat().st_mode&0o111)
        self.assertEqual(hashlib.sha256(BIN.read_bytes()).hexdigest(),manifest['binary_sha256'])
        for p,d in manifest['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        expected=f'INFO root-css64-v1 64 63 1 23 40 8388608 1000000 {manifest["source_sha256"]["src/axiom_gtc/root_css64.py"]} {SOURCE_ROOT_APEDP_COMMIT} {SOURCE_ROOT_FAMILY_SHA256} {SOURCE_ROOT_TIGHTENING_SHA256}'
        self.assertEqual(run(['INFO']),[expected])

    def compare_output(self,responses,expected):
        self.assertEqual(len(responses),len(expected))
        for output,ex in zip(responses,expected):
            v=output.split()
            if isinstance(ex,str):self.assertEqual(output,ex)
            elif ex[0]=='AMP':
                self.assertEqual(v[0],'AMP');self.assertLess(abs(complex(float(v[1]),float(v[2]))-ex[1]),1e-12)
            elif ex[0]=='SYN':
                self.assertEqual(v[0],'SYN');self.assertEqual(tuple(map(int,v[1:])),ex[1])
            elif ex[0]=='STATE':
                self.assertEqual(v[0],'STATE');self.assertEqual(tuple(map(int,v[5:])),ex[1][2:]);np.testing.assert_allclose([complex(float(v[1]),float(v[2])),complex(float(v[3]),float(v[4]))],ex[1][:2],rtol=0,atol=1e-12)
            else:self.fail(ex)

    def test_seeded_frame_syndrome_and_amplitude_queries(self):
        code=root64_code();q=CSSCodeSector(code,(.6,.8j));rng=random.Random(261226);cmd=['STATE .6 0 0 .8'];exp=['OK']
        # 132 sequential frames with low-weight, dense, extreme and spectator masks.
        for step in range(132):
            if step==0:x=z=(1<<64)-1
            elif step==1:x=1<<63;z=1<<63
            elif step%2:x=rng.getrandbits(64);z=rng.getrandbits(64)
            else:x=sum(1<<p for p in rng.sample(range(64),step%8));z=sum(1<<p for p in rng.sample(range(64),step%7))
            cmd.extend([f'PAULI {x:#x} {z}', 'SYNDROME','GET']);q.pauli(x,z);exp += ['OK',('SYN',q.syndrome()),('STATE',get(q))]
            for k in range(16):
                word=code.lx if k%2 else 0
                for row in code.sx:
                    if rng.randrange(2):word^=row
                if k%4==3:word^=1<<63
                index=word^q.x
                cmd.append(f'AMP {index:#x}');exp.append(('AMP',q.amplitude(index)))
        self.compare_output(run(cmd),exp)

    def test_bounded_recovery_and_undetected_logical_controls(self):
        code=root64_code();decoder=LowWeightCSSDecoder(code);rng=random.Random(451);cmd=[];exp=[];abstained=0;admitted=0
        for w in range(9):
            for j in range(20):
                q=CSSCodeSector(code,(.6,.8j));x=z=0
                for site in rng.sample(range(64),w):
                    k=rng.randrange(1,4);x|=(k&1)<<site;z|=(k>>1)<<site
                q.pauli(x,z);cmd.extend(['STATE .6 0 0 .8',f'PAULI {x} {z}','SYNDROME','CORRECT','GET']);syn=q.syndrome();res=q.correct(decoder)
                if res is None:abstained+=1;self.assertGreater(w,3)
                else:admitted+=1
                exp.extend(['OK','OK',('SYN',syn),'ABSTAIN' if res is None else ('SYN',res),('STATE',get(q))])
        self.assertGreater(abstained,0);self.assertGreaterEqual(admitted,80)
        for x,z in [(code.lx,0),(0,code.lz),(code.lx,code.lz),(1<<63,1<<63)]:
            q=CSSCodeSector(code,(.6,.8j)).pauli(x,z);syn=q.correct(decoder)
            cmd.extend(['STATE .6 0 0 .8',f'PAULI {x} {z}','CORRECT','GET']);exp.extend(['OK','OK',('SYN',syn),('STATE',get(q))])
        self.compare_output(run(cmd),exp)

    def test_logical_gate_and_arbitrary_unitary_trajectory(self):
        q=CSSCodeSector(root64_code(),(.6,.8j));rng=random.Random(606);cmd=['STATE .6 0 0 .8'];exp=['OK']
        gates={'H':np.array([[1,1],[1,-1]],complex)/np.sqrt(2),'X':np.array([[0,1],[1,0]],complex),'Z':np.diag([1,-1]).astype(complex),'S':np.diag([1,1j]),'T':np.diag([1,np.exp(1j*np.pi/4)])}
        for j in range(256):
            if j%5==0:
                theta=rng.random()*np.pi;phi=rng.random()*np.pi;u=np.array([[np.cos(theta),-np.sin(theta)*np.exp(-1j*phi)],[np.sin(theta)*np.exp(1j*phi),np.cos(theta)]],complex)
                cmd.append('UNITARY '+' '.join(str(v) for c in u.flat for v in (c.real,c.imag)))
            else:
                name=rng.choice(list(gates));u=gates[name];cmd.append('LOGICAL '+name)
            q.logical(u);cmd.append('GET');exp.extend(['OK',('STATE',get(q))])
        self.compare_output(run(cmd),exp)

    def test_negative_inputs_abstain_without_state_mutation(self):
        q=CSSCodeSector(root64_code(),(.6,.8j));q.pauli(1,0);cmd=['STATE .6 0 0 .8','PAULI 1 0','GET'];exp=['OK','OK',('STATE',get(q))]
        for bad in ['PAULI -1 0','PAULI 0x 0','PAULI 18446744073709551616 0','PAULI 0x10000000000000000 0','PAULI 1 2 extra','AMP -4','AMP 18446744073709551616','STATE 1 1 0 0','STATE nan 0 0 0','STATE inf 0 0 0','STATE 1e999 0 0 0','LOGICAL BAD','LOGICAL H','CANON','UNITARY 0 0 0 0 0 0 0 0','UNITARY 1 0 0 0 0 0 1 0','WHAT','GET extra']:
            cmd.extend([bad,'GET']);exp.extend(['ERR domain',('STATE',get(q))])
        cmd.extend(['X'*1100,'GET']);exp.extend(['ERR line',('STATE',get(q))]);self.compare_output(run(cmd,expected_code=1),exp)


if __name__=='__main__':unittest.main()
