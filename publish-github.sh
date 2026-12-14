#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=https://github.com/psalmprax/axiom-gtc.git
feature=feature/reference-foundation
for cmd in git python3 cmake c++; do command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }; done
checkout=${1:-"${source_dir}-github"}
if [[ -e "$checkout" || -L "$checkout" ]]; then echo "Destination already exists: $checkout" >&2; exit 1; fi
# Clone the existing feature branch. Never create a repository or force a ref.
git clone --single-branch --branch "$feature" -- "$repo" "$checkout"
checkout=$(cd -- "$checkout" && pwd -P)
# Preserve remote root TODO, LIMITATIONS, README and research roadmap. Copy
# allowlisted implementation files and local history only; reject conflicts.
python3 - "$source_dir" "$checkout" <<'PY'
from pathlib import Path
import shutil, sys
src,dst=map(Path,sys.argv[1:])
files={}
for name in ['pyproject.toml','.gitignore','verify-local.sh','publish-github.sh','.github/workflows/ci.yml','docs/ARCHITECTURE.md','docs/PUBLISHING.md']:
    files[name]=src/name
for folder, suffixes in [('src',{'.py'}),('tests',{'.py'}),('native',{'.cpp','.h','.txt'})]:
    for path in (src/folder).rglob('*'):
        if path.is_file() and path.suffix in suffixes and '__pycache__' not in path.parts:
            files[path.relative_to(src).as_posix()]=path
for path in (src/'docs').glob('validation-dev*.txt'):
    files[path.relative_to(src).as_posix()]=path
for name in ['README.md','TODO.md','LIMITATIONS.md','PROGRESS.md']:
    files[f'docs/local-dev7/{name}']=src/name
for name in ['README.md','TODO.md','LIMITATIONS.md','docs/PERFORMANCE_RESEARCH_ROADMAP.md']:
    p=dst/name
    if not p.is_file() or p.is_symlink(): raise SystemExit(f'Missing expected remote documentation: {name}')
for rel,path in files.items():
    target=dst/rel
    if not path.is_file() or path.is_symlink(): raise SystemExit(f'Invalid source: {rel}')
    if any(p.is_symlink() for p in (target,*target.parents) if p!=dst and dst in p.parents): raise SystemExit(f'Symlink destination: {rel}')
    if target.exists() and (not target.is_file() or target.read_bytes()!=path.read_bytes()):
        raise SystemExit(f'Conflicting remote file: {rel}. Review manually; no overwrite.')
for rel,path in files.items():
    target=dst/rel
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
readme=dst/'README.md'
marker='docs/local-dev7/README.md'
if marker not in readme.read_text():
    with readme.open('a') as f:
        f.write('\n## Native foundation snapshot\n\n- [Local dev7 build and usage](docs/local-dev7/README.md)\n- [Local dev7 progress](docs/local-dev7/PROGRESS.md)\n- [Validation log](docs/validation-dev7.txt)\n\nRun `bash verify-local.sh` from the repository root.\n')
PY
# Test the actual imported source. Do not push if any test fails.
(cd -- "$checkout" && bash verify-local.sh)
git -C "$checkout" add -- .
git -C "$checkout" diff --cached --check
if ! git -C "$checkout" diff --cached --quiet; then
  git -C "$checkout" commit -m 'Import validated native dev7 reference foundation'
fi
git -C "$checkout" push origin "HEAD:refs/heads/$feature"
echo "Source imported to $feature. Checkout: $checkout"
echo 'Verify exact-head CI and review changes before opening or merging a PR to stage.'
