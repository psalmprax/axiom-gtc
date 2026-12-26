"""Verify native geometry header against the exact Python CSS source, without importing it."""
import ast
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
P=HERE.parent.parent/'src/axiom_gtc/css_code_sector.py'
source=P.read_bytes(); tree=ast.parse(source);d={}
for node in tree.body:
    if isinstance(node,ast.Assign):
        for target in node.targets:
            if isinstance(target,ast.Name) and target.id in ('CYCLIC64_X','CYCLIC64_Z','SOURCE_CYCLIC_COMMIT','SOURCE_CYCLIC_RECEIPT_SHA256'):
                d[target.id]=ast.literal_eval(node.value)
            if isinstance(target,ast.Tuple) and all(isinstance(t,ast.Name) for t in target.elts) and tuple(t.id for t in target.elts)==('CYCLIC64_LX','CYCLIC64_LZ'):
                d['LX'],d['LZ']=ast.literal_eval(node.value)
header='/* Generated from exact GTC css_code_sector.py; see build script. */\n#ifndef AXIOM_CSS64_GEOMETRY_H\n#define AXIOM_CSS64_GEOMETRY_H\n#include <stdint.h>\n'
header+=f'#define CSS64_PY_SHA "{hashlib.sha256(source).hexdigest()}"\n#define CSS64_APEDP_SHA "{d["SOURCE_CYCLIC_COMMIT"]}"\n#define CSS64_RECEIPT_SHA "{d["SOURCE_CYCLIC_RECEIPT_SHA256"]}"\n'
for name,key in [('sx','CYCLIC64_X'),('sz','CYCLIC64_Z')]:
    header+=f'static const uint64_t {name}[]={{\n'+'\n'.join('    UINT64_C(0x%016x),'%v for v in d[key])+'\n};\n'
header+='static const uint64_t lx=UINT64_C(0x%016x), lz=UINT64_C(0x%016x);\n#endif\n'%(d['LX'],d['LZ'])
if (HERE/'geometry.h').read_text()!=header:
    raise SystemExit('Native geometry header differs from the pinned Python simulator; freeze a new native version rather than silently updating.')
print('Native geometry matches Python CSS masks and source SHA-256.')
