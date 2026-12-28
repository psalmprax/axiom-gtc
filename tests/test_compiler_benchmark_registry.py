import importlib.util,json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('compiler_benchmark_registry',ROOT/'scripts/compiler_benchmark_registry.py');registry=importlib.util.module_from_spec(spec);spec.loader.exec_module(registry)

def test_frozen_registry_rebuild_and_provenance():
    d=registry.generate();assert d==json.loads(registry.DEST.read_text());assert d['incumbent_revision']=='R31';assert d['historical_revision']=='R29';assert d['score']['source_revision']=='R31';assert all(r['R30_replayed'] for r in d['suites']['frozen_single_observable']);assert all(r['R31_replayed'] for r in d['suites']['frozen_single_observable']);assert d['score']['value']>d['score']['historical_R30'];assert len(d['suites']['general_full_unitary'])==40;assert sum(r['R30_replayed'] for r in d['suites']['general_full_unitary'])==14;assert sum(r['optimal_t'] is not None for r in d['suites']['intrinsic_phase_rank'])==17;assert d['other_tracks']['hybrid_quantum_llm']['status']=='TRANSFER_EVALUATED_CPU_INCUMBENT_RETAINED';assert d['other_tracks']['hybrid_quantum_llm']['preserved_test_predictions']==81296

def test_numeric_no_regression_gate():
    d=registry.generate();s='general_full_unitary';rows=[{'id':r['id'],'metrics':{m:v['value'] for m,v in r['metrics'].items()},'verified':True,'receipt':'test-only independent receipt reference'} for r in d['suites'][s]]
    result=registry.check_candidate(d,s,rows);assert result['numeric_gate_passed'] and result['ties']==80
    rows[0]['metrics']['cx']+=1;assert not registry.check_candidate(d,s,rows)['numeric_gate_passed']
    with pytest.raises(ValueError):registry.check_candidate(d,s,rows[:-1])
    rows[0]['verified']=False
    with pytest.raises(ValueError):registry.check_candidate(d,s,rows)
