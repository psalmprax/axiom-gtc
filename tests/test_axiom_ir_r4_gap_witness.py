"""Replay the fixed-transcript finite affine counterexample without raw KMB."""
import gzip,json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VERIFY=ROOT/'scripts/axiom_ir_r4/verify_rank_witness.py'
WITNESS=ROOT/'docs/evidence/axiom-ir-r4-gap/fixed_transcript_rows.tsv.gz'
EXPECTED_SHA='81811a885efc16d0b6cfa109892a5dd43dc20c9910cb32bafa5312ef51384563'

class GapWitnessTests(unittest.TestCase):
    def run_verify(self,p):
        return subprocess.run([sys.executable,str(VERIFY),str(p)],capture_output=True,text=True)
    def test_exact_published_witness(self):
        result=self.run_verify(WITNESS)
        self.assertEqual(result.returncode,0,result.stderr)
        d=json.loads(result.stdout)
        self.assertEqual(d['sha256'],EXPECTED_SHA)
        self.assertEqual(d['samples'],1024)
        self.assertEqual(d['results'],[
            {'cut':123063890,'rest_rank':877,'with_target_rank':889,'rank_increment':12},
            {'cut':147752384,'rest_rank':843,'with_target_rank':855,'rank_increment':12}])
    def test_malformed_row_rejected(self):
        lines=gzip.decompress(WITNESS.read_bytes()).splitlines()
        lines[0]=lines[0][:-1]
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'bad.gz';p.write_bytes(gzip.compress(b'\n'.join(lines)+b'\n'))
            self.assertNotEqual(self.run_verify(p).returncode,0)
    def test_rank_deficient_target_rejected(self):
        lines=gzip.decompress(WITNESS.read_bytes()).splitlines()
        q0=lines[0].split()[2];assert len(q0)==1024
        for i,line in enumerate(lines):
            if line.startswith(b'123063890\t881\t'):
                lines[i]=b'123063890\t881\t'+q0;break
        else:self.fail('missing target')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'dependent.gz';p.write_bytes(gzip.compress(b'\n'.join(lines)+b'\n'))
            self.assertNotEqual(self.run_verify(p).returncode,0)
