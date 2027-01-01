"""Independent integer walk oracle for the two native terminal kernels.

Use a finite tree (no triangles/quadrangles and no paired corrections). Direct
path enumeration checks the forward transfer's actual frontier, while a list
of weighted directed arcs independently checks both continuation norms. This
is not a certificate for a large noisy physical circuit.
"""
from ctypes import CDLL, POINTER, c_char_p, c_int, c_uint64, create_string_buffer
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import sys

A = 10**40
S = 10**9
EDGES = [(0, 1, S // 2), (1, 2, S // 4), (1, 3, S // 5), (3, 4, S // 2)]
ARCS = [(u, v, w) for i, j, w in EDGES for u, v in ((i, j), (j, i))]
N = 5
START, END = 0, 4


def continuation(limit, terminal_only):
    value = [A * (not terminal_only or v == END) for _, v, _ in ARCS]
    acc = [0] * len(ARCS)
    maxima = []
    for _ in range(limit):
        value = [(sum(w * value[j] for j, (x, _, w) in enumerate(ARCS)
                       if v == x and j != i ^ 1) + S - 1) // S
                 for i, (_, v, _) in enumerate(ARCS)]
        acc = [a + b for a, b in zip(acc, value)]
        maxima.append(max(value))
    return acc, value, maxima


def check_terminal(executable):
    length = 5
    acc, last, _ = continuation(length, True)
    _, _, maxima = continuation(16, False)
    with TemporaryDirectory() as tmp:
        fixture = Path(tmp) / 'tree.txt'
        fixture.write_text(f'{N} {len(EDGES)} {length} 1\n{END}\n' +
                           ''.join(f'{u} {v} {w}\n' for u, v, w in EDGES))
        proc = run([executable, str(fixture)], check=True, capture_output=True,
                   text=True, timeout=30)
    actual = [list(map(int, row.split())) for row in proc.stdout.splitlines()]
    assert actual == [[max(acc), max(last)], maxima], (actual, maxima)


def check_transfer(library):
    k = 2
    tails, back, _ = continuation(128, True)
    # Enumerate finite tree paths. All edge probabilities have denominators
    # 2, 4 or 5, so the fixed-point products below are exactly representable.
    paths = [(i, A * w // S) for i, (u, _, w) in enumerate(ARCS) if u == START]
    terminal = sum(v for i, v in paths if ARCS[i][1] == END)
    for _ in range(1, k):
        paths = [(j, mass * w // S) for i, mass in paths
                 for j, (u, _, w) in enumerate(ARCS)
                 if u == ARCS[i][1] and j != i ^ 1]
        terminal += sum(v for i, v in paths if ARCS[i][1] == END)
    frontier = sum(mass for _, mass in paths)
    dot = sum(mass * tails[i] for i, mass in paths)
    expected = [terminal, frontier, dot, max(back), 128, 0, 0]
    # Exercise the actual shared library's trusted-input ABI.
    word = c_uint64
    ptr = POINTER(word)
    fn = CDLL(library).transfer
    fn.argtypes = [word, word, ptr, ptr, ptr, ptr, ptr, word,
                   ptr, word, ptr, word, word, c_char_p, word]
    fn.restype = c_int
    words = lambda xs: (word * len(xs))(*xs)
    uv = words([u for u, _, _ in ARCS])
    weight = words([w for _, _, w in ARCS])
    start = words([int(i == START) for i in range(N)])
    end = words([int(i == END) for i in range(N)])
    out = create_string_buffer(1024)
    args = (N, len(ARCS), uv, weight, start, end, None, 0, None, 0, None, 0)
    assert fn(*args, k, out, len(out)) == 0
    actual = list(map(int, out.value.split()))
    assert actual == expected, (actual, expected)
    assert fn(*args, 3, out, len(out)) != 0  # odd transfer depth refused
    assert fn(*args, k, out, 1) != 0        # insufficient output capacity refused


if __name__ == '__main__':
    check_transfer(sys.argv[1])
    check_terminal(sys.argv[2])
