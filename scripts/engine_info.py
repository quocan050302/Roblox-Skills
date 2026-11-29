#!/usr/bin/env python3
"""Report deterministic Unified Engine identity, Git revision, and source fingerprint.

Works identically when invoked directly from the Git repo or through either the
Antigravity or Codex symlinked skill adapters.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ENGINE_GLOBS = (
    'kit/run.py',
    'kit/blox/*.py',
    'scripts/run.py',
    'scripts/doctor.py',
    'scripts/verify.py',
    'scripts/voice_adapters.py',
    'scripts/inspect_scene.py',
    'scripts/smoke.py',
    'scripts/engine_info.py',
)


def _git(repo_root, *args):
    try:
        r = subprocess.run(
            ['git', '-C', str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def detect_adapter(invoked_path):
    s = str(invoked_path)
    if '.gemini/config/skills/' in s or '/adapters/antigravity/' in s:
        return 'antigravity'
    if '.agents/skills/' in s or '/adapters/codex/' in s:
        return 'codex'
    return 'direct'


def compute_engine_fingerprint(repo_root):
    root = Path(repo_root)
    files = set()
    for pat in ENGINE_GLOBS:
        for p in root.glob(pat):
            if p.is_file():
                files.add(p.relative_to(root).as_posix())
    h = hashlib.sha256()
    per_file = {}
    for rel in sorted(files):
        data = (root / rel).read_bytes()
        fh = hashlib.sha256(data).hexdigest()
        per_file[rel] = fh
        h.update(f'{rel}:{fh}\n'.encode('utf8'))
    return h.hexdigest(), per_file


def collect_engine_info(invoked_file=None, include_files=False):
    invoked = os.path.abspath(invoked_file or __file__)
    resolved = Path(__file__).resolve()
    repo_root = resolved.parents[1]
    digest, per_file = compute_engine_fingerprint(repo_root)
    dirty_raw = _git(repo_root, 'status', '--porcelain')
    info = {
        'agent_adapter': detect_adapter(invoked),
        'invoked_path': invoked,
        'resolved_script': str(resolved),
        'engine_root': str(repo_root),
        'git_branch': _git(repo_root, 'branch', '--show-current'),
        'git_commit': _git(repo_root, 'rev-parse', 'HEAD'),
        'git_remote': _git(repo_root, 'remote', 'get-url', 'origin'),
        'git_dirty': bool(dirty_raw) if dirty_raw is not None else None,
        'engine_files_count': len(per_file),
        'engine_sha256': digest,
        'python_version': sys.version.split()[0],
        'python_executable': sys.executable,
        'virtual_env': os.environ.get('VIRTUAL_ENV'),
        'hf_home': os.environ.get('HF_HOME') or str(Path.home() / '.cache' / 'huggingface'),
    }
    if include_files:
        info['engine_files'] = per_file
    return info


def main():
    as_json = '--json' in sys.argv
    include_files = '--files' in sys.argv
    info = collect_engine_info(invoked_file=__file__, include_files=include_files)
    if as_json:
        print(json.dumps(info, indent=2))
    else:
        print(
            f"[engine] adapter={info['agent_adapter']} branch={info['git_branch']} "
            f"commit={str(info['git_commit'])[:12]} dirty={info['git_dirty']} "
            f"files={info['engine_files_count']} sha256={info['engine_sha256'][:16]}"
        )
        print(f"[engine] root={info['engine_root']}")
        print(f"[engine] python={info['python_version']} ({info['python_executable']})")
        print(f"[engine] hf_home={info['hf_home']}")


if __name__ == '__main__':
    main()
