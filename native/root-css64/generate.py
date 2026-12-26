"""Deterministically derive candidate native source/geometry from prior CLI and root sector."""
import argparse
import ast
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
p=ROOT/'src/axiom_gtc/root_css64.py'; prior=ROOT/'native/css64/css64.c'
source=p.read_bytes(); tree=ast.parse(source);d={}
for node in tree.body:
    if isinstance(node,ast.Assign):
        for target in node.targets:
            if isinstance(target,ast.Name) and target.id in ('ROOT64_X','ROOT64_Z','SOURCE_ROOT_APEDP_COMMIT','SOURCE_ROOT_FAMILY_SHA256','SOURCE_ROOT_TIGHTENING_SHA256'):
                d[target.id]=ast.literal_eval(node.value)
            if isinstance(target,ast.Tuple) and all(isinstance(t,ast.Name) for t in target.elts) and tuple(t.id for t in target.elts)==('ROOT64_LX','ROOT64_LZ'):
                d['LX'],d['LZ']=ast.literal_eval(node.value)
header='/* Generated from exact GTC root_css64.py; see generate.py. */\n#ifndef AXIOM_CSS64_GEOMETRY_H\n#define AXIOM_CSS64_GEOMETRY_H\n#include <stdint.h>\n'
header+=f'#define CSS64_PY_SHA "{hashlib.sha256(source).hexdigest()}"\n#define CSS64_APEDP_SHA "{d["SOURCE_ROOT_APEDP_COMMIT"]}"\n#define CSS64_RECEIPT_SHA "{d["SOURCE_ROOT_FAMILY_SHA256"]}"\n#define CSS64_TIGHTENING_SHA "{d["SOURCE_ROOT_TIGHTENING_SHA256"]}"\n'
for name,key in [('sx','ROOT64_X'),('sz','ROOT64_Z')]:
    header+=f'static const uint64_t {name}[]={{\n'+'\n'.join('    UINT64_C(0x%016x),'%v for v in d[key])+'\n};\n'
header+='static const uint64_t lx=UINT64_C(0x%016x), lz=UINT64_C(0x%016x);\n#endif\n'%(d['LX'],d['LZ'])
# Code geometry is parameterized by the generated header. These two checked
# substitutions adapt only the historical one-branch normalization and INFO.
# Retain the prior executable and its source hashes unchanged.
code=prior.read_text()
# Require exact expected old tokens; changes must not silently match zero/multiple locations.
old='INFO css64-v1 64 63 1 %zu %zu 524288 1000000 %s %s %s\\n",NX,NZ,CSS64_PY_SHA,CSS64_APEDP_SHA,CSS64_RECEIPT_SHA'
new='INFO root-css64-v1 64 63 1 %zu %zu 8388608 1000000 %s %s %s %s\\n",NX,NZ,CSS64_PY_SHA,CSS64_APEDP_SHA,CSS64_RECEIPT_SHA,CSS64_TIGHTENING_SHA'
for old_token,new_token in [('0x1.6a09e667f3bcdp-10','0x1.6a09e667f3bcdp-12'),(old,new)]:
    if code.count(old_token)!=1:raise SystemExit('Prior native source changed; review candidate adaptation')
    code=code.replace(old_token,new_token)
code='/* Generated from native/css64/css64.c; root-family normalization and INFO. */\n'+code
parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args()
for filename,text in [('geometry.h',header),('root_css64.c',code)]:
    path=HERE/filename
    if args.write:path.write_text(text)
    elif path.read_text()!=text:raise SystemExit(f'Generated {filename} differs from tracked source')
print('Root CSS64 native source and geometry match generated candidate.')
