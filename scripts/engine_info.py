#!/usr/bin/env python3
"""Report deterministic Unified Engine identity, Git revision, and comprehensive
source/config/asset fingerprint across Antigravity and Codex adapters (Windows + macOS + Linux).

Separates source fingerprint from build/render-time manifest provenance and runtime inventory hash.
Canonical byte policy normalizes text line endings (CRLF -> LF) and uses POSIX relative paths
so `engine_sha256` is identical across Windows and macOS checkouts of the same source tree.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime_paths

SOURCE_DIRS = (
    'kit',
    'scripts',
)
SOURCE_EXTS = {'.py', '.sh', '.ps1', '.cmd', '.json', '.yaml', '.yml'}
TEXT_NORMALIZE_EXTS = {'.py', '.sh', '.ps1', '.cmd', '.json', '.yaml', '.yml', '.md', '.txt'}
EXCLUDE_PARTS = {'__pycache__', '.venv', 'runtime', 'projects', 'config.json'}
ASSET_KEY_FILES = (
    'kit/assets/brand/fonts/LilitaOne-Regular.ttf',
    'requirements.txt',
    'requirements-voice.txt',
)


def _git(repo_root: Path, *args: str) -> Optional[str]:
    try:
        r = subprocess.run(
            ['git', '-C', str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def detect_adapter(invoked_path) -> str:
    s = str(invoked_path or '').replace('\\', '/').lower()
    if '.gemini/config/skills/' in s or '/adapters/antigravity/' in s:
        return 'antigravity'
    if '.codex/skills/' in s or '.agents/skills/' in s or '/adapters/codex/' in s:
        return 'codex'
    hint = str(os.environ.get('BLOX_ADAPTER') or '').strip().lower()
    if hint in ('antigravity', 'codex'):
        return hint
    return 'direct'


def _canonical_file_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    if path.suffix.lower() in TEXT_NORMALIZE_EXTS:
        # Canonical LF normalization so Windows CRLF and macOS LF produce identical content hashes
        raw = raw.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    return raw


def compute_engine_fingerprint(repo_root) -> Tuple[str, Dict[str, str]]:
    """Hash all source/script/schema modules plus core asset files affecting render output."""
    root = Path(repo_root).resolve()
    files = set()
    for dname in SOURCE_DIRS:
        base = root / dname
        if not base.is_dir():
            continue
        for p in base.rglob('*'):
            if not p.is_file() or p.is_symlink():
                continue
            rel_parts = set(p.relative_to(root).parts)
            if rel_parts & EXCLUDE_PARTS:
                continue
            if p.suffix.lower() in SOURCE_EXTS:
                files.add(p.relative_to(root).as_posix())
    for rel in ASSET_KEY_FILES:
        p = root / rel
        if p.is_file():
            files.add(rel)

    h = hashlib.sha256()
    per_file: Dict[str, str] = {}
    for rel in sorted(files):
        fh = hashlib.sha256(_canonical_file_bytes(root / rel)).hexdigest()
        per_file[rel] = fh
        h.update(f'{rel}:{fh}\n'.encode('utf8'))
    return h.hexdigest(), per_file


def compute_runtime_inventory_hash(rt_root: Path) -> Optional[str]:
    """Compute separate logical inventory digest over verified runtime index records (path-independent)."""
    idx_dir = Path(rt_root) / 'audio_index'
    if not idx_dir.is_dir():
        return None
    logical_rows = []
    for fname, id_key, sha_key in (
        ('music_local_inventory.json', 'track_id', 'local_sha256'),
        ('sfx_local_inventory.json', 'id', 'sha256'),
        ('user_meme_inventory.json', 'id', 'sha256'),
    ):
        fp = idx_dir / fname
        if not fp.is_file():
            continue
        try:
            doc = json.loads(fp.read_text(encoding='utf8'))
            for r in doc.get('records') or []:
                logical_rows.append((
                    fname,
                    str(r.get(id_key) or ''),
                    str(r.get(sha_key) or ''),
                    str(r.get('status') or ''),
                    str(r.get('rights_status') or ''),
                ))
        except Exception:
            continue
    if not logical_rows:
        return None
    logical_rows.sort()
    h = hashlib.sha256()
    for row in logical_rows:
        h.update(('|'.join(row) + '\n').encode('utf8'))
    return h.hexdigest()


def collect_engine_info(invoked_file=None, include_files=False, runtime_root_override=None):
    invoked = os.path.abspath(invoked_file or __file__)
    resolved = Path(__file__).resolve()
    repo_root = resolved.parents[1]
    digest, per_file = compute_engine_fingerprint(repo_root)
    dirty_raw = _git(repo_root, 'status', '--porcelain')
    dirty_diff_hash = None
    if dirty_raw:
        diff_txt = _git(repo_root, 'diff', 'HEAD') or ''
        dirty_diff_hash = hashlib.sha256((dirty_raw + '\n' + diff_txt).encode('utf8')).hexdigest()[:16]
    rt_root = runtime_paths.resolve_runtime_root(runtime_root_override)
    hf_home = runtime_paths.resolve_hf_home(runtime_root_override)
    info = {
        'agent_adapter': detect_adapter(invoked),
        'invoked_path': invoked,
        'resolved_script': str(resolved),
        'engine_root': str(repo_root),
        'host_os': platform.system(),
        'host_arch': platform.machine(),
        'git_branch': _git(repo_root, 'branch', '--show-current'),
        'git_commit': _git(repo_root, 'rev-parse', 'HEAD'),
        'git_tree': _git(repo_root, 'rev-parse', 'HEAD^{tree}'),
        'git_remote': _git(repo_root, 'remote', 'get-url', 'origin'),
        'git_dirty': bool(dirty_raw) if dirty_raw is not None else None,
        'git_dirty_diff_hash': dirty_diff_hash,
        'engine_files_count': len(per_file),
        'engine_sha256': digest,
        'fingerprint_policy': 'canonical_lf_posix_relpath_v2',
        'runtime_inventory_sha256': compute_runtime_inventory_hash(rt_root),
        'python_version': sys.version.split()[0],
        'python_executable': sys.executable,
        'virtual_env': os.environ.get('VIRTUAL_ENV'),
        'hf_home': str(hf_home),
        'blox_runtime_root': str(rt_root),
        'blox_runtime_root_source': runtime_paths.runtime_root_source(runtime_root_override),
    }
    if include_files:
        info['engine_files'] = per_file
    return info


def main():
    as_json = '--json' in sys.argv
    include_files = '--files' in sys.argv
    rt_ovr = None
    if '--runtime-root' in sys.argv:
        idx = sys.argv.index('--runtime-root')
        if idx + 1 < len(sys.argv):
            rt_ovr = sys.argv[idx + 1]
    info = collect_engine_info(invoked_file=__file__, include_files=include_files, runtime_root_override=rt_ovr)
    if as_json:
        print(json.dumps(info, indent=2))
    else:
        print(
            f"[engine] adapter={info['agent_adapter']} os={info['host_os']} branch={info['git_branch']} "
            f"commit={str(info['git_commit'])[:12]} dirty={info['git_dirty']} "
            f"files={info['engine_files_count']} sha256={info['engine_sha256'][:16]}"
        )
        print(f"[engine] root={info['engine_root']}")
        print(f"[engine] runtime_root={info['blox_runtime_root']} ({info['blox_runtime_root_source']})")
        print(f"[engine] python={info['python_version']} ({info['python_executable']})")
        print(f"[engine] hf_home={info['hf_home']}")


if __name__ == '__main__':
    main()
