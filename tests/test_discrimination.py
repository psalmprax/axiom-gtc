import os
import random
import shutil
import subprocess
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from axiom_gtc.discrimination import scores, choose, _SPAN, CUDA_PLANS


def brute(row, d):
    worst = max(sum(x <= y <= x+d for y in row) for x in row)
    pairs = sum(abs(x-y) <= d for i, x in enumerate(row) for y in row[:i])
    return worst, pairs


@unittest.skipIf(np is None, "optional numpy")
class Tests(unittest.TestCase):
    def parity(self, plan):
        rng = random.Random(1422)
        for n in (1, 2, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257):
            rows = [[rng.randrange(-9, 10) for _ in range(n)] for _ in range(9)]
            d = [0, 0, 1, 2, 4, 9, 12, 14, 18]
            ref = tuple(brute(r, v) for r, v in zip(rows, d))
            self.assertEqual(scores(rows, d, plan=plan), ref)
        self.assertEqual(scores([[0, 2, 4], [-(2**31), 0, 2**31-1]], [2, 2**32-1], plan=plan),
                         ((2, 2), (3, 3)))
        self.assertEqual(scores([[7]*4096], [0], plan=plan), ((4096, 8386560),))
        self.assertEqual(choose([[2, 7], [4, 5]], [0, 0], plan=plan), 0)

    def test_reference(self):
        self.parity("numpy")
        self.parity("batched")

    @unittest.skipUnless(shutil.which("cc") and os.name == "posix", "requires cc")
    def test_cpu(self):
        self.parity("cpu")

    @unittest.skipUnless(os.environ.get("GTC_TEST_CUDA") == "1", "requires CuPy and GPU")
    def test_gpu(self):
        for plan in CUDA_PLANS:
            self.parity(plan)

    @unittest.skipUnless(shutil.which("c++"), "requires c++")
    def test_device_arithmetic_on_host(self):
        main = """
        int main() {
            int a[4096];
            for (int j=0; j<4096; ++j) a[j] = j/4-500;
            a[0] = -2147483647-1;
            a[4095] = 2147483647;
            for (unsigned d : {0u, 1u, 21u, 2147483647u, 4294967295u}) {
                for (unsigned j=0; j<4096; ++j) {
                    unsigned ref = 0;
                    for (unsigned i=0; i<j; ++i) ref += (long long)a[j]-a[i] <= d;
                    if (span(a,j,d) != ref) return 1;
                }
            }
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["c++", "-std=c++11", "-O2", "-include", "initializer_list", "-x", "c++",
                            "-", "-o", "test"], cwd=tmp, input="#define INLINE inline\n"+_SPAN+main,
                           text=True, check=True)
            subprocess.run(["./test"], cwd=tmp, check=True)

    def test_reject(self):
        for a, d in (([], []), ([[1.0]], [0]), ([[1]], [-1]), ([[1]], [0, 1]),
                     ([[1]], [2**32]), ([[2**31]], [1]), ([[1]*4097], [0])):
            with self.assertRaises(ValueError):
                scores(a, d)
        with self.assertRaises(ValueError):
            scores([[1]], [0], plan="gpu")


if __name__ == "__main__":
    unittest.main()
