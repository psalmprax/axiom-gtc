"""Run host-specific worker calibration; no global defaults changed."""
import sys,json
from axiom_gtc import NativeEngine,calibrate_sparse_workers
with NativeEngine(sys.argv[1]).sparse_arithmetic_workspace() as ws:
    profile,evidence=calibrate_sparse_workers(ws,rounds=7)
    print(json.dumps({'profile':profile.entries,'evidence_ns':evidence}))
