import os
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from axiom_gtc import NativeEngine, IsolatedNativeEngine, NativeWorkerError


@unittest.skipUnless(sys.platform.startswith('linux') and os.environ.get('GTC_NATIVE_LIBRARY'),'Linux/native library required')
class AllIsolatedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib=os.environ['GTC_NATIVE_LIBRARY']
        cls.direct=NativeEngine(lib)
        cls.worker=IsolatedNativeEngine(lib)

    def test_all_operation_families(self):
        calls=[('valuation',(Fraction(8,9),2),{}),
               ('padic_abs',(Fraction(8,9),2),{}),
               ('crt',([-1,-1],[3,5]),{}),
               ('crt_recover',([-1,-1],[3,5],-8,6),{}),
               ('finite_field_rank',([[1,0],[0,8]],2),{}),
               ('smith_invariants',([[1,0],[0,8]],),{}),
               ('planar_cost_interval',([(0,0),(1,1),(3,0)],7),{'precision':128}),
               ('planar_cost_interval',([(0,0),(Fraction(1,2**4095),0)],2**64-1),{'precision':128}),
               ('planar_shared_bit_cost',([(0,0),(3,0),(0,4)],2),{}),
               ('chain_plan',([1,1,1,2,2],),{}),
               ('live_chain_plan',([1,1,1,2,2],),{'objective':'peak','max_live_entries':12}),
               ('execute_chain',([[[2]],[[3]]],),{}),
               ('execute_live_chain',([[[Fraction(2,3)]],[[3]]],),{'objective':'peak'})]
        for name,args,kwargs in calls:
            with self.subTest(name=name):
                self.assertEqual(getattr(self.worker,name)(*args,**kwargs),getattr(self.direct,name)(*args,**kwargs))
        self.assertEqual(self.worker.crt(iter([-1,-1]),iter([3,5])),(14,15))

    def test_rejection_and_failure_types(self):
        for name,args,kwargs in [
            ('valuation',(0,2),{}),('padic_abs',(1,4),{}),('crt',([1,1],[3,3]),{}),
            ('finite_field_rank',([[1]],2),{'max_operations':0}),
            ('smith_invariants',([[1]],),{'max_minor_work':0}),
            ('planar_cost_interval',([(0,0)],),{'precision':0}),
            ('chain_plan',([2,0],),{}),('live_chain_plan',([1,1,1,2,2],),{'max_live_entries':11}),
            ('execute_chain',([[[2]],[[3]]],),{'max_multiplications':0}),
            ('execute_live_chain',([[[2**4095]],[[2]]],),{})]:
            with self.subTest(name=name),self.assertRaises(ValueError):
                getattr(self.worker,name)(*args,**kwargs)
        with self.assertRaises(ArithmeticError):self.worker.planar_shared_bit_cost([(0,0),(Fraction(1,2**70),0)])
        with self.assertRaises(OverflowError):self.worker.planar_shared_bit_cost([(0,0),(2**4095,0)])
        with self.assertRaises(ValueError):self.worker._call('__getattribute__','_lib')
        with self.assertRaises(NativeWorkerError):
            IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'],wall_seconds=0.000001).valuation(8,2)
        with self.assertRaises(ValueError):
            IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'],transfer_bytes=128).crt([2**4095],[3])
        with self.assertRaises(NativeWorkerError):
            # Modest inputs, but high-precision interval endpoints exceed the
            # transfer cap; no partial result may escape.
            IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'],transfer_bytes=1024).planar_cost_interval([(0,0),(1,1)],7,precision=128)

    def test_actual_process_limits(self):
        # Trusted local test harness, not a worker operation or public API.
        # Verify the exact same limit setter rejects an excessive allocation
        # and terminates a CPU-consuming subprocess.
        root=str(Path(__file__).resolve().parents[1]/'src')
        prefix='import sys; sys.path.insert(0,sys.argv[1]); from axiom_gtc.isolated import _set_limits; _set_limits(64*1024**2,1,1024); '
        mem=subprocess.run([sys.executable,'-I','-S','-c',prefix+'exec("try:\\n bytearray(256*1024**2)\\nexcept MemoryError:\\n sys.exit(42)\\nsys.exit(1)")',root],capture_output=True,timeout=5)
        self.assertEqual(mem.returncode,42,mem.stderr)
        import signal
        cpu=subprocess.run([sys.executable,'-I','-S','-c',prefix+'exec("while True: pass")',root],capture_output=True,timeout=8)
        self.assertIn(cpu.returncode,(-signal.SIGKILL,-signal.SIGXCPU))
