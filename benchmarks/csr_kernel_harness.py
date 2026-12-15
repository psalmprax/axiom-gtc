"""Build the isolated CSR function with a minimal default-budget guard.

This is for native-kernel timing only, not a full library or full integration
test. Accept the path to the exact native/src/gtc.cpp revision and an output .so.
"""
import argparse
import subprocess
from pathlib import Path

PREAMBLE = r'''#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <type_traits>
#include <memory>
#include <stdexcept>
constexpr size_t entries=100000;
constexpr uint64_t work_limit=10000000;
thread_local size_t input_remaining=64*1024*1024,output_limit=64*1024*1024;
struct InputBudgetExceeded{};struct OutputBudgetExceeded{};
void require(bool v){if(!v)throw std::invalid_argument("invalid");}
void check_output(size_t c,size_t a){if(c>output_limit||a>output_limit-c)throw OutputBudgetExceeded{};}
template<class F> int guard(F f){input_remaining=64*1024*1024;try{f();return 0;}catch(const InputBudgetExceeded&){return 5;}catch(const OutputBudgetExceeded&){return 4;}catch(const std::invalid_argument&){return 1;}catch(...){return 2;}}
'''
MARKER = '// Optional ABI 10 extension. Caller owns buffers; publish only on success.'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('output');args=p.parse_args()
    code=Path(args.source).read_text()
    suffix=code[code.index(MARKER):]
    src=Path(args.output).with_suffix('.cpp')
    src.write_text(PREAMBLE+suffix)
    subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra','-Wpedantic','-Werror',
                    '-fPIC','-shared',str(src),'-o',args.output],check=True)
