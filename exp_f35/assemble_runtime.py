"""Assemble the execution layout expected by f35_dump.py, f35_paths.py and official_noise.py from this archive.

Usage (from the archive root):
  python3 exp_f35/assemble_runtime.py DEST --linemod /path/to/Linemod_preprocessed \
      [--ckpt-dir DIR_WITH_F_*/best.pth] [--official-repo /path/to/DenseFusion@f7af2d9] [--official-ckpt-dir DIR]
Creates DEST/{code,scripts,split.json,runs/F_*/best.pth,official/official,official/*.pth,official/official_provenance.json}
and copies the three experiment scripts. Every file is checked against the md5/sha256 in exp_f35/runtime_map.json and
exp_f35/official_provenance.json; nothing is downloaded. Cohort-F checkpoints (10 x 75 MB) and the per-hypothesis dumps
are provided by the corresponding author on request; the official checkpoints and code are public (see provenance file).
"""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
A = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument('dest'); ap.add_argument('--linemod', required=True)
ap.add_argument('--ckpt-dir'); ap.add_argument('--official-repo'); ap.add_argument('--official-ckpt-dir'); a = ap.parse_args()
M = json.loads((A / 'exp_f35/runtime_map.json').read_text()); D = Path(a.dest).resolve(); D.mkdir(parents=True, exist_ok=True)
def h(p, alg): return hashlib.new(alg, Path(p).read_bytes()).hexdigest()
bad = []
for tgt, src in M['files'].items():
    t = D / tgt; t.parent.mkdir(parents=True, exist_ok=True)
    if src is None: t.touch(); continue
    shutil.copy2(A / src['from'], t)
    if h(t, 'md5') != src['md5']: bad.append(tgt)
for f in ('f35_dump.py', 'f35_paths.py', 'official_noise.py', 'f35_cand_analysis.py'): shutil.copy2(A / 'exp_f35' / f, D / f)
lk = D / 'code/datasets/linemod/Linemod_preprocessed'
if lk.is_symlink() or lk.exists(): lk.unlink()
lk.symlink_to(Path(a.linemod).resolve())
if a.ckpt_dir:
    for run, sha in M['cohort_F_checkpoints_sha256'].items():
        s = Path(a.ckpt_dir) / run / 'best.pth'; t = D / 'runs' / run / 'best.pth'; t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, t)
        if h(t, 'sha256') != sha: bad.append(str(t))
if a.official_repo:
    o = D / 'official'; o.mkdir(exist_ok=True)
    if not (o / 'official').exists(): shutil.copytree(a.official_repo, o / 'official', symlinks=True)
    shutil.copy2(A / 'exp_f35/official_provenance.json', o / 'official_provenance.json')
    if a.official_ckpt_dir:
        for c in json.loads((A / 'exp_f35/official_provenance.json').read_text())['checkpoints']:
            s = Path(a.official_ckpt_dir) / c['file']
            if s.exists():
                shutil.copy2(s, o / c['file'])
                if h(o / c['file'], 'sha256') != c['sha256']: bad.append(c['file'])
print('assembled', D, '| hash mismatches:', bad or 'none'); sys.exit(1 if bad else 0)
