"""Verify or replay the immutable QEC64 code-sector baseline (opt-in only)."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / 'benchmarks/qec64-code-sector-frozen-v1.json'
MANIFEST_SHA256 = 'a43a8262dfa7f4536b86d2e1e650ea851934ca91019c37c53c04008b16b77d4a'
HISTORICAL = ROOT / 'benchmarks/qec-code-sector-benchmark.json'
sys.path.insert(0, str(ROOT / 'benchmarks'))
from historical_provenance import git_bytes, historical_snapshot, verify_historical_sources



def need(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_identity(root=None, manifest_path=MANIFEST_PATH):
    need(file_sha(manifest_path) == MANIFEST_SHA256, 'frozen manifest SHA-256 mismatch')
    manifest = json.loads(manifest_path.read_text())
    if root is None:
        verify_historical_sources(ROOT, manifest['frozen_commit'], manifest['frozen_tree'],
                                  manifest['source_sha256'])
        need(file_sha(HISTORICAL) == manifest['source_sha256']['benchmarks/qec-code-sector-benchmark.json'],
             'frozen historical receipt SHA-256 mismatch')
    else:
        for path, digest in manifest['source_sha256'].items():
            need(file_sha(root / path) == digest, f'frozen source SHA-256 mismatch: {path}')
    return manifest


def runtime_env(root=ROOT):
    env = os.environ.copy()
    env.pop('PYTHONOPTIMIZE', None)  # Original benchmark uses assertions.
    # Retain optional dependency locations, while preventing current checkout imports.
    entries = [str(root / 'src')]
    for item in env.get('PYTHONPATH', '').split(os.pathsep):
        if item:
            path = Path(item).resolve()
            if path != ROOT and ROOT not in path.parents:
                entries.append(str(path))
    env['PYTHONPATH'] = os.pathsep.join(entries)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    return env


def verify_workload(manifest):
    """Check explicit frozen workload in an isolated pinned-source process."""
    with historical_snapshot(ROOT, manifest['frozen_commit'], manifest['frozen_tree'],
                             ['src', 'benchmarks/qec_code_sector_benchmark.py']) as source:
        verify_workload_snapshot(manifest, source)


def verify_workload_snapshot(manifest, source):
    command = ('import runpy,sys,json; m=runpy.run_path(sys.argv[1]); '
               'm["_verify_workload_local"](json.loads(sys.argv[2]),sys.argv[3])')
    subprocess.run([sys.executable, '-c', command, __file__, json.dumps(manifest), str(source)],
                   cwd=source, env=runtime_env(source), check=True)


def _verify_workload_local(manifest, source):
    source = Path(source)
    for key, value in runtime_env(source).items():
        if key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[key] = value
    sys.path.insert(0, str(source / 'src'))
    spec = importlib.util.spec_from_file_location('frozen_qec64_generator', source / 'benchmarks/qec_code_sector_benchmark.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work = manifest['workload']
    inputs = [[[float(c.real).hex(), float(c.imag).hex()] for c in state] for state in module.state_inputs()]
    need(inputs == work['preparation_inputs_hex'], 'generated logical input bits differ from frozen workload')
    need(list(module.WINNER_BLOCKS) == work['blocks'], 'code geometry mismatch')
    need(module.ATOL == work['phase_sensitive_absolute_error_limit'], 'correctness tolerance mismatch')
    rng = random.Random(work['trajectory_seed'])
    events = []
    for j in range(work['trajectory_rounds']):
        x = z = 0
        for q in rng.sample(range(work['physical_data_qubits']), j % 4):
            e = rng.randrange(1, 4)
            x |= (e & 1) << q
            z |= ((e >> 1) & 1) << q
        events.append((x, z))
    # Match the two deliberate syndrome-invisible controls, not random-only events.
    events[8] = ((1 << 9) - 1, 0)
    events[17] = (0, sum(1 << block[0] for block in module.blocks(module.WINNER_BLOCKS)))
    need([[f'{x:016x}', f'{z:016x}'] for x, z in events] == work['trajectory_pauli_masks_hex'], 'Pauli event panel mismatch')
    rng = random.Random(work['logical_seed'])
    gates = [rng.choice(work['logical_gate_order']) for _ in range(work['logical_gate_count'])]
    need(gates == work['logical_gates'], 'abstract logical gate panel mismatch')


def exact(record, key, expected):
    need(type(record[key]) is type(expected) and record[key] == expected, f'{key}: expected {expected!r}, got {record[key]!r}')


def numeric(record, key, *, positive=False, ceiling=None):
    v = record[key]
    ok = type(v) in (float, int) and math.isfinite(v) and (v > 0 if positive else v >= 0)
    need(ok and (ceiling is None or v < ceiling), f'{key}: invalid or out of tolerance')
    return v


def same_number(actual, expected, label):
    need(type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0), f'inconsistent timing arithmetic: {label}')


def replay_provenance(manifest):
    return {'measured_source_commit': manifest['frozen_commit'],
            'measured_source_tree': manifest['frozen_tree'],
            'manifest_sha256': MANIFEST_SHA256}


def verify_receipt(receipt, manifest):
    """Verify shape, counters, correctness bounds and timing arithmetic, not timing claims.

    This is consistency checking; only a local replay or authentic receipt proves run provenance.
    """
    if 'replay_provenance' in receipt:
        exact(receipt, 'replay_provenance', replay_provenance(manifest))
    work, expected = manifest['workload'], manifest['expected']
    for key in ('source_existing_GTC_commit', 'source_qec_commit', 'scope'):
        exact(receipt, key, manifest[key])
    for key in ('blocks', 'physical_data_qubits', 'logical_qubits', 'repeats'):
        exact(receipt, key, work[key])
    tol = work['phase_sensitive_absolute_error_limit']
    preps = receipt['repeat_trials']['preparation']
    traces = receipt['repeat_trials']['trajectories']
    need(len(preps) == len(traces) == work['repeats'], 'incomplete timing trials')
    need(receipt['matched_prep'] == preps[0] and receipt['matched_qec_rounds'] == traces[0], 'duplicate first trial disagrees')
    errors = []
    for trial in preps:
        rows = trial['rows']
        need(len(rows) == len(work['preparation_inputs_hex']), 'incomplete preparation panel')
        for i, row in enumerate(rows):
            exact(row, 'input', i)
            for k, v in expected['preparation_row_counters'].items():
                exact(row, k, v)
            for k in ('phase_sensitive_overlap_error_star', 'phase_sensitive_overlap_error_chain'):
                errors.append(numeric(row, k, ceiling=tol))
            for route in ('star', 'chain', 'direct'):
                numeric(row, route + '_seconds', positive=True)
        for route in ('star', 'chain', 'direct'):
            k = 'median_' + route + '_seconds'
            same_number(trial[k], statistics.median(row[route + '_seconds'] for row in rows), k)
        for route in ('star', 'chain'):
            k = 'speedup_vs_' + route
            same_number(trial[k], trial['median_' + route + '_seconds'] / trial['median_direct_seconds'], k)
    for trace in traces:
        for k, v in expected['trajectory_counters'].items():
            exact(trace, k, v)
        errors.append(numeric(trace, 'max_phase_sensitive_overlap_error', ceiling=tol))
        for k in ('reference_setup_seconds', 'compact_setup_seconds', 'reference_round_seconds', 'compact_round_seconds', 'final_materialization_seconds'):
            numeric(trace, k, positive=True)
        ref = trace['reference_setup_seconds'] + trace['reference_round_seconds']
        compact = trace['compact_setup_seconds'] + trace['compact_round_seconds'] + trace['final_materialization_seconds']
        same_number(trace['reference_end_to_end_seconds'], ref, 'reference end to end')
        same_number(trace['compact_end_to_end_seconds'], compact, 'compact end to end')
        same_number(trace['speedup_rounds_only'], trace['reference_round_seconds']/trace['compact_round_seconds'], 'round speedup')
        same_number(trace['speedup_end_to_end_with_final_mps'], ref/compact, 'end-to-end speedup')
    logic = receipt['logical_gate_panel']
    exact(logic, 'abstract_logical_steps', expected['logical_gate_count'])
    for k in ('independent_amplitude_error', 'final_phase_sensitive_overlap_error'):
        errors.append(numeric(logic, k, ceiling=tol))
    summary = receipt['timing_summary']
    for key, panel, subkey in (
        ('prep_median_chain_seconds', preps, 'median_chain_seconds'),
        ('prep_median_direct_seconds', preps, 'median_direct_seconds'),
        ('trajectory_reference_median_seconds', traces, 'reference_end_to_end_seconds'),
        ('trajectory_compact_median_seconds', traces, 'compact_end_to_end_seconds'),
    ):
        same_number(summary[key], statistics.median(x[subkey] for x in panel), key)
    for key, panel, subkey in (
        ('prep_chain_speedup_per_trial', preps, 'speedup_vs_chain'),
        ('trajectory_speedup_per_trial', traces, 'speedup_end_to_end_with_final_mps'),
    ):
        need(len(summary[key]) == work['repeats'], 'incomplete summary trial ratios')
        for actual, expected_ratio in zip(summary[key], (x[subkey] for x in panel)):
            same_number(actual, expected_ratio, key)
    for ratio, numerator, denominator in (
        ('prep_ratio_of_medians', 'prep_median_chain_seconds', 'prep_median_direct_seconds'),
        ('trajectory_ratio_of_medians','trajectory_reference_median_seconds', 'trajectory_compact_median_seconds'),
    ):
        same_number(summary[ratio], summary[numerator]/summary[denominator], ratio)
    return {'correctness_and_counters': 'pass', 'max_error': max(errors), 'timing_arithmetic': 'pass', 'timing_performance_certified': False, 'timing_summary': summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', metavar='NEW_RECEIPT', type=Path, help='Run exact three-trial panel, writing a new receipt (slow; refuses overwrite).')
    p.add_argument('--verify-receipt', type=Path, help='Validate a receipt structurally; does not authenticate execution.')
    a = p.parse_args()
    if a.replay and a.verify_receipt:
        p.error('Choose replay or receipt validation, not both.')
    if a.replay and a.replay.exists():
        p.error('Replay receipt already exists; choose a different output path.')
    manifest = verify_identity()
    historical = json.loads(HISTORICAL.read_text())
    verify_receipt(historical, manifest)
    if a.verify_receipt:
        result = verify_receipt(json.loads(a.verify_receipt.read_text()), manifest)
        result['provenance'] = 'receipt consistency only, not authenticated replay'
    elif a.replay:
        with historical_snapshot(ROOT, manifest['frozen_commit'], manifest['frozen_tree'],
                                 ['src', 'benchmarks/qec_code_sector_benchmark.py']) as source:
            verify_workload_snapshot(manifest, source)
            out = source / 'receipt.json'
            subprocess.run([sys.executable, str(source/'benchmarks/qec_code_sector_benchmark.py'), '--out', str(out), '--repeats', str(manifest['workload']['repeats'])], cwd=source, env=runtime_env(source), check=True, stdout=sys.stderr)
            receipt = json.loads(out.read_text())
            receipt['replay_provenance'] = replay_provenance(manifest)
            result = verify_receipt(receipt, manifest)
            with a.replay.open('x') as output:
                output.write(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        result['provenance'] = 'locally replayed pinned Git commit/tree and fixed workload'
        result['runtime'] = {'python': receipt['python'], 'numpy': receipt['numpy']}
    else:
        result = verify_receipt(historical, manifest)
        result['provenance'] = 'hash-pinned historical receipt, not a fresh timing run'
    result['identity_sha256'] = MANIFEST_SHA256
    result['frozen_commit'] = manifest['frozen_commit']
    result['frozen_tree'] = manifest['frozen_tree']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
