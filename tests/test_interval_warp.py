"""Host functional simulation only. This does not compile PTX or time a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from axiom_gtc.interval_policy import _SOURCE, _TILED

PRE = r'''
#include <array>
#include <barrier>
#include <thread>
#include <vector>
#include <cstdlib>
#include <cstdint>
#define __global__
struct Index { int x; };
thread_local Index threadIdx;
Index blockIdx, blockDim{128};
std::barrier<> syncwarp(32);
int laneValues[32];

int __shfl_sync(unsigned active, int x, int source) {
    if (active != 0xffffffffu || source < 0 || source >= 32) std::abort();
    laneValues[threadIdx.x%32] = x;
    syncwarp.arrive_and_wait();
    int v = laneValues[source];
    syncwarp.arrive_and_wait();
    return v;
}

unsigned __ballot_sync(unsigned active, bool value) {
    if (active != 0xffffffffu) std::abort();
    laneValues[threadIdx.x%32] = value;
    syncwarp.arrive_and_wait();
    unsigned votes = 0;
    for (int i=0; i<32; ++i) votes |= unsigned(laneValues[i]) << i;
    syncwarp.arrive_and_wait();
    return votes;
}
'''
POST = r'''
int main() {
    // Execute full warps in sequence. Includes trailing rows in the last block.
    for (int n: {1, 24, 31, 32, 33, 63, 64}) {
        int m = 5;
        std::vector<int> lo(n*m), hi(n*m);
        std::vector<unsigned long long> out(n*m+1, 0);
        for (int j=0; j<m*n; ++j) {
            lo[j] = j<n ? INT32_MIN : (j*7)%13-5;
            hi[j] = j<n ? INT32_MAX : lo[j]+j%5;
        }
        for (int row=0; row<8; ++row) {
            blockIdx.x = row/4;
            std::vector<std::thread> warp;
            for (int lane=0; lane<32; ++lane)
                warp.emplace_back([&,lane] {
                    threadIdx.x = (row%4)*32+lane;
                    interval_masks(lo.data(), hi.data(), out.data(), m, n);
                });
            for (auto& runner: warp) runner.join();
        }
        if (out.back()) return 2;
        for (int j=0; j<n*m; ++j) {
            unsigned long long want = 0;
            for (int i=0; i<n; ++i) {
                int k = (j/n)*n+i;
                if (lo[k]<=lo[j] && lo[j]<=hi[k]) want |= 1ull << i;
            }
            if (out[j] != want) return 1;
        }
    }
}
'''


@unittest.skipUnless(shutil.which('c++') and os.name == 'posix', 'requires C++20 with barriers')
class WarpTest(unittest.TestCase):
    def test_ballot(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work)/'check'
            subprocess.run(['c++', '-std=c++20', '-O2', '-pthread', '-x', 'c++', '-', '-o', str(exe)],
                           input=PRE+_SOURCE+POST, text=True, check=True, timeout=60)
            subprocess.run([str(exe)], check=True, timeout=60)


    def test_packed_rows(self):
        # Exercise all rows, partial tail tiles and one fully empty warp.
        # Avoid redundant empty warps: they execute every barrier despite
        # doing no work, making this host-only test timeout on busy CPUs.
        post = (POST.replace('1, 24, 31, 32, 33, 63, 64', '1, 7, 8, 9, 15, 16, 17, 24, 31, 32')
                .replace('m = 5', 'm = 17')
                .replace('row<8', 'row<(m*(n<=8?8:n<=16?16:32)+31)/32+1')
                .replace('interval_masks(', 'tiled_masks('))
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work)/'check'
            subprocess.run(['c++', '-std=c++20', '-O2', '-pthread', '-x', 'c++', '-', '-o', str(exe)],
                           input=PRE+_TILED+post, text=True, check=True, timeout=60)
            subprocess.run([str(exe)], check=True, timeout=90)
