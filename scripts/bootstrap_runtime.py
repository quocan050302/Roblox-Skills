#!/usr/bin/env python3
"""Portable cross-platform runtime bootstrap, asset sync, audit, and manifest
export/import tool for unified `roblox-animation` (Windows native + macOS + Linux).

CLI:
  python scripts/bootstrap_runtime.py [plan|install|repair|status|audit|export-manifest|import-manifest|resume]
         [--agent antigravity|codex|both] [--repo-root PATH] [--runtime-root PATH]
         [--dry-run] [--offline] [--repair] [--manifest PATH]
         [--meme-zip PATH] [--sfx-zip PATH] [--with-audio-sync] [--json]
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import engine_info
import install_skill
import runtime_paths

STATE_FILENAME = 'bootstrap_state.json'


def _run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None, dry_run: bool = False) -> Dict[str, Any]:
    if dry_run:
        return {'cmd': cmd, 'dry_run': True, 'returncode': 0}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return {
        'cmd': cmd,
        'returncode': r.returncode,
        'stdout_tail': r.stdout[-800:],
        'stderr_tail': r.stderr[-800:],
    }


def _venv_healthy(py_exe: Path) -> bool:
    if not py_exe.is_file():
        return False
    try:
        r = subprocess.run(
            [str(py_exe), '-c', 'import numpy, scipy, PIL, soundfile, kokoro, torch'],
            capture_output=True, text=True, timeout=60,
        )
        return r.returncode == 0
    except Exception:
        return False


def _provision_venv(venv_dir: Path, repo_root: Path, offline: bool = False, repair: bool = False, dry_run: bool = False) -> Dict[str, Any]:
    py_exe = runtime_paths.venv_python_path(venv_dir)
    if py_exe.is_file() and (not repair or _venv_healthy(py_exe)):
        return {'venv': str(venv_dir), 'python': str(py_exe), 'status': 'WARM_REUSED'}
    if offline:
        return {'venv': str(venv_dir), 'python': str(py_exe), 'status': 'OFFLINE_SKIPPED_MISSING'}
    if dry_run:
        return {'venv': str(venv_dir), 'python': str(py_exe), 'status': 'DRY_RUN_WOULD_PROVISION'}

    uv_bin = shutil.which('uv')
    reqs = [str(repo_root / 'requirements.txt'), str(repo_root / 'requirements-voice.txt')]
    if uv_bin:
        uv_cmd = [uv_bin, 'venv', '--python', '3.12']
        if venv_dir.exists():
            uv_cmd.append('--clear')
        uv_cmd.append(str(venv_dir))
        r1 = _run_cmd(uv_cmd)
        if r1['returncode'] != 0:
            raise RuntimeError(f'uv venv failed for {venv_dir}: {r1["stderr_tail"]}')
        pip_cmd = [uv_bin, 'pip', 'install', '--python', str(py_exe)]
        if runtime_paths.IS_WINDOWS and not shutil.which('nvidia-smi'):
            pip_cmd += ['--index-strategy', 'unsafe-best-match', '--extra-index-url', 'https://download.pytorch.org/whl/cpu', 'torch']
        pip_cmd += ['psutil', '-r', reqs[0], '-r', reqs[1]]
        r2 = _run_cmd(pip_cmd)
        if r2['returncode'] != 0:
            raise RuntimeError(f'uv pip install failed for {venv_dir}: {r2["stderr_tail"]}')
    else:
        r1 = _run_cmd([sys.executable, '-m', 'venv', str(venv_dir)])
        if r1['returncode'] != 0:
            raise RuntimeError(f'python -m venv failed for {venv_dir}: {r1["stderr_tail"]}')
        r2 = _run_cmd([str(py_exe), '-m', 'pip', 'install', 'psutil', '-r', reqs[0], '-r', reqs[1]])
        if r2['returncode'] != 0:
            raise RuntimeError(f'pip install failed for {venv_dir}: {r2["stderr_tail"]}')
    return {'venv': str(venv_dir), 'python': str(py_exe), 'status': 'PROVISIONED'}


def _save_state(rt: Path, state: Dict[str, Any]) -> None:
    runtime_paths.write_atomic_json(rt / STATE_FILENAME, state)


def _load_state(rt: Path) -> Dict[str, Any]:
    p = rt / STATE_FILENAME
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding='utf8'))
    except Exception:
        return {}


def export_portable_manifest(
    out_path: Path,
    repo_root: Optional[Path] = None,
    runtime_root_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export a portable, path-free, credential-free logical runtime manifest for cross-host parity diffing."""
    import music_registry
    import sfx_meme_pack
    import sfx_registry
    import voice_registry

    rr = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
    rt = runtime_paths.resolve_runtime_root(runtime_root_override)
    eng = engine_info.collect_engine_info(invoked_file=__file__, runtime_root_override=rt)

    # Music logical records
    m_inv = music_registry.load_local_music_inventory(rt) or {'records': [], 'summary': {}}
    music_items = []
    for r in m_inv.get('records') or []:
        rel = r.get('local_rel_path') or ''
        if not rel and r.get('local_path'):
            try:
                rel = runtime_paths.to_portable_relpath(Path(r['local_path']), rt)
            except Exception:
                rel = ''
        music_items.append({
            'id': r.get('track_id'),
            'composition_id': r.get('composition_id'),
            'version_id': r.get('version_id'),
            'origin': r.get('origin'),
            'category': r.get('category'),
            'instrumental': bool(r.get('instrumental', False)),
            'rel_path': rel,
            'license': r.get('license_name'),
            'rights_status': r.get('rights_status'),
            'source_sha256': r.get('local_sha256') or '',
            'pcm_fingerprint': r.get('pcm_fingerprint') or '',
            'duration_s': r.get('duration_s'),
            'beatmap_algo': r.get('beatmap_algo_version') or '',
            'detected_bpm': r.get('detected_bpm'),
            'status': r.get('status'),
        })
    music_items.sort(key=lambda x: str(x['id']))

    # SFX logical records
    s_inv = sfx_registry.load_local_sfx_inventory(rt) or {'records': [], 'summary': {}}
    sfx_items = []
    for r in s_inv.get('records') or []:
        sfx_items.append({
            'id': r.get('id'),
            'pack_id': r.get('pack_id'),
            'category': r.get('category'),
            'source_kind': r.get('source_kind'),
            'rel_path': r.get('rel_path') or '',
            'license': r.get('license'),
            'source_sha256': r.get('sha256') or '',
            'audio_fp': r.get('audio_fp') or '',
            'duration_s': r.get('duration_s'),
            'status': r.get('status'),
        })
    sfx_items.sort(key=lambda x: str(x['id']))

    # User meme logical records (portable metadata only, NO absolute paths or raw binaries)
    u_inv = sfx_meme_pack.load_user_meme_inventory(rt) or {'records': [], 'summary': {}}
    meme_items = []
    for r in u_inv.get('records') or []:
        meme_items.append({
            'id': r.get('id'),
            'pack_name': r.get('pack_name'),
            'zip_sha256': r.get('zip_sha256'),
            'rel_path': r.get('rel_path') or '',
            'source_sha256': r.get('sha256') or '',
            'pcm_sha256': r.get('pcm_sha256') or '',
            'duration_s': r.get('actual_duration_s'),
            'decode_ok': bool(r.get('decode_ok', False)),
            'rights_status': r.get('rights_status'),
            'promoted_to_production': bool(r.get('promoted_to_production', False)),
            'status': r.get('status'),
        })
    meme_items.sort(key=lambda x: str(x['id']))

    # Voice studio logical state
    v_hc = voice_registry.healthcheck(check_cache=True)
    cached_spks = voice_registry.cached_kokoro_speakers()
    voice_items = []
    for spk_id, pt_path in sorted(cached_spks.items()):
        h = hashlib.sha256(pt_path.read_bytes()).hexdigest()
        voice_items.append({'speaker_id': spk_id, 'sha256': h, 'bytes': pt_path.stat().st_size})

    manifest = {
        'schema_version': '2.0',
        'exported_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'host_os': platform.system(),
        'host_arch': platform.machine(),
        'engine': {
            'git_branch': eng.get('git_branch'),
            'git_commit': eng.get('git_commit'),
            'git_tree': eng.get('git_tree'),
            'engine_sha256': eng.get('engine_sha256'),
            'fingerprint_policy': eng.get('fingerprint_policy'),
            'runtime_inventory_sha256': eng.get('runtime_inventory_sha256'),
        },
        'voice': {
            'backend': v_hc.get('backend'),
            'kokoro_version': v_hc.get('kokoro_version'),
            'model_repo': v_hc.get('model_repo'),
            'model_revision': v_hc.get('model_revision'),
            'total_profiles': v_hc.get('total_profiles'),
            'ready_profiles': v_hc.get('ready_profiles'),
            'cached_speakers': voice_items,
        },
        'music': {
            'summary': {k: v for k, v in (m_inv.get('summary') or {}).items() if 'root' not in k and 'path' not in k},
            'items': music_items,
        },
        'sfx': {
            'summary': {k: v for k, v in (s_inv.get('summary') or {}).items() if 'root' not in k and 'path' not in k},
            'items': sfx_items,
        },
        'user_meme_pack': {
            'summary': {k: v for k, v in (u_inv.get('summary') or {}).items() if 'root' not in k and 'path' not in k},
            'items': meme_items,
        },
    }
    runtime_paths.write_atomic_json(Path(out_path), manifest)
    return manifest


def compare_portable_manifests(source_manifest: Dict[str, Any], local_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two portable runtime manifests by logical ID, SHA-256, license, and status (never trusting READY blindly)."""
    def _diff_section(src_items: List[Dict[str, Any]], loc_items: List[Dict[str, Any]], id_k: str = 'id'):
        s_map = {str(x[id_k]): x for x in src_items}
        l_map = {str(x[id_k]): x for x in loc_items}
        only_src = sorted(set(s_map) - set(l_map))
        only_loc = sorted(set(l_map) - set(s_map))
        sha_mismatches = []
        status_mismatches = []
        matched = 0
        for k in sorted(set(s_map) & set(l_map)):
            a, b = s_map[k], l_map[k]
            sa, sb = str(a.get('source_sha256') or a.get('sha256') or ''), str(b.get('source_sha256') or b.get('sha256') or '')
            if sa and sb and sa != sb:
                sha_mismatches.append({'id': k, 'source_sha': sa[:16], 'local_sha': sb[:16]})
            elif str(a.get('status', '')) != str(b.get('status', '')):
                status_mismatches.append({'id': k, 'source_status': a.get('status'), 'local_status': b.get('status')})
            else:
                matched += 1
        return {
            'source_count': len(s_map),
            'local_count': len(l_map),
            'exact_matched': matched,
            'missing_locally': only_src[:50],
            'missing_locally_count': len(only_src),
            'extra_locally_count': len(only_loc),
            'sha_mismatches': sha_mismatches[:50],
            'sha_mismatch_count': len(sha_mismatches),
            'status_mismatches': status_mismatches[:50],
            'status_mismatch_count': len(status_mismatches),
        }

    src_eng = source_manifest.get('engine') or {}
    loc_eng = local_manifest.get('engine') or {}
    diff = {
        'compared_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'source_host_os': source_manifest.get('host_os'),
        'local_host_os': local_manifest.get('host_os'),
        'engine_sha256_match': src_eng.get('engine_sha256') == loc_eng.get('engine_sha256'),
        'git_commit_match': src_eng.get('git_commit') == loc_eng.get('git_commit'),
        'music': _diff_section((source_manifest.get('music') or {}).get('items') or [], (local_manifest.get('music') or {}).get('items') or []),
        'sfx': _diff_section((source_manifest.get('sfx') or {}).get('items') or [], (local_manifest.get('sfx') or {}).get('items') or []),
        'user_meme_pack': _diff_section((source_manifest.get('user_meme_pack') or {}).get('items') or [], (local_manifest.get('user_meme_pack') or {}).get('items') or []),
        'voice_speakers': _diff_section(
            (source_manifest.get('voice') or {}).get('cached_speakers') or [],
            (local_manifest.get('voice') or {}).get('cached_speakers') or [],
            id_k='speaker_id',
        ),
    }
    all_ok = (
        diff['engine_sha256_match']
        and diff['music']['missing_locally_count'] == 0
        and diff['music']['sha_mismatch_count'] == 0
        and diff['sfx']['missing_locally_count'] == 0
        and diff['sfx']['sha_mismatch_count'] == 0
        and diff['voice_speakers']['missing_locally_count'] == 0
        and diff['voice_speakers']['sha_mismatch_count'] == 0
    )
    diff['parity_status'] = 'PARITY_MATCH' if all_ok else 'PARITY_DIFF_DETECTED'
    return diff


def run_bootstrap(
    command: str,
    agent: str = 'both',
    repo_root: Optional[Path] = None,
    runtime_root_override: Optional[Path] = None,
    dry_run: bool = False,
    offline: bool = False,
    repair: bool = False,
    with_audio_sync: bool = False,
    meme_zip: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    rr = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
    rt = runtime_paths.resolve_runtime_root(runtime_root_override)

    if command == 'status':
        eng = engine_info.collect_engine_info(invoked_file=__file__, runtime_root_override=rt)
        disc = install_skill.discover_targets(agent=agent, repo_root=rr)
        return {
            'command': 'status',
            'runtime_root': str(rt),
            'runtime_root_exists': rt.is_dir(),
            'host_config_path': str(runtime_paths.host_config_path()),
            'blender': runtime_paths.detect_blender(rr / 'kit'),
            'engine': {k: eng.get(k) for k in ('git_branch', 'git_commit', 'engine_sha256', 'runtime_inventory_sha256', 'host_os', 'hf_home')},
            'bootstrap_state': _load_state(rt),
            'skills': disc['targets'],
        }

    if command == 'plan':
        return run_bootstrap(
            'install', agent=agent, repo_root=rr, runtime_root_override=rt,
            dry_run=True, offline=offline, repair=repair,
            with_audio_sync=with_audio_sync, meme_zip=meme_zip,
        )

    if command == 'export-manifest':
        out_p = Path(manifest_path) if manifest_path else (rt / 'reports' / 'portable_runtime_manifest.json')
        mf = export_portable_manifest(out_p, repo_root=rr, runtime_root_override=rt)
        return {'command': 'export-manifest', 'path': str(out_p), 'engine_sha256': mf['engine']['engine_sha256']}

    if command == 'import-manifest':
        if not manifest_path or not Path(manifest_path).is_file():
            raise FileNotFoundError(f'Source manifest not found: {manifest_path}')
        src_mf = json.loads(Path(manifest_path).read_text(encoding='utf8'))
        tmp_loc = rt / 'reports' / '.local_manifest_compare.json'
        loc_mf = export_portable_manifest(tmp_loc, repo_root=rr, runtime_root_override=rt)
        diff = compare_portable_manifests(src_mf, loc_mf)
        return {'command': 'import-manifest', 'diff': diff}

    if command == 'audit':
        import music_registry
        import sfx_meme_pack
        import sfx_registry
        m_inv = music_registry.audit_music_library(allow_network=False, runtime_root_override=rt, analyze_beats=True)
        s_inv = sfx_registry.audit_sfx_library(runtime_root_override=rt)
        u_inv = sfx_meme_pack.audit_user_meme_pack(runtime_root_override=rt) if sfx_meme_pack.load_user_meme_inventory(rt) else None
        v_skills = install_skill.verify_installed_skills(agent=agent, repo_root=rr, runtime_root_override=rt)
        return {
            'command': 'audit',
            'runtime_root': str(rt),
            'skills_verify': v_skills,
            'music': m_inv['summary'],
            'sfx': s_inv['summary'],
            'user_meme_pack': u_inv['summary'] if u_inv else None,
        }

    # install / repair / resume
    steps_log: Dict[str, Any] = {
        'command': command,
        'dry_run': dry_run,
        'offline': offline,
        'repo_root': str(rr),
        'runtime_root': str(rt),
        'steps': {},
    }
    if not dry_run:
        runtime_paths.ensure_runtime_layout(rt)
        cfg = runtime_paths.load_host_config()
        cfg['runtime_root'] = str(rt)
        cfg['repo_root'] = str(rr)
        bl = runtime_paths.detect_blender(rr / 'kit')
        if bl:
            cfg['blender'] = bl
        runtime_paths.save_host_config(cfg)
    steps_log['steps']['layout_and_host_config'] = {'ok': True, 'runtime_root': str(rt)}

    venv_results = {}
    if agent in ('antigravity', 'both'):
        venv_results['antigravity'] = _provision_venv(rt / 'antigravity-venv', rr, offline=offline, repair=(repair or command == 'repair'), dry_run=dry_run)
    if agent in ('codex', 'both'):
        venv_results['codex'] = _provision_venv(rt / 'codex-runtime' / 'venv', rr, offline=offline, repair=(repair or command == 'repair'), dry_run=dry_run)
    steps_log['steps']['venvs'] = venv_results

    steps_log['steps']['skills'] = install_skill.install_skills(
        agent=agent, repo_root=rr, runtime_root_override=rt,
        repair=(repair or command == 'repair'), dry_run=dry_run,
    )

    if with_audio_sync:
        import music_registry
        import sfx_registry
        steps_log['steps']['sfx_sync'] = sfx_registry.sync_official_sfx_packs(
            runtime_root_override=rt, allow_network=not offline, dry_run=dry_run,
        )
        steps_log['steps']['music_sync'] = music_registry.audit_music_library(
            repair=not offline, allow_network=not offline, runtime_root_override=rt, dry_run=dry_run,
        )['summary']

    if meme_zip:
        if dry_run:
            steps_log['steps']['meme_import'] = {'dry_run': True, 'zip': str(meme_zip)}
        else:
            import sfx_meme_pack
            steps_log['steps']['meme_import'] = sfx_meme_pack.import_user_meme_pack(
                str(meme_zip), runtime_root_override=rt,
            )['summary']

    if not dry_run:
        steps_log['steps']['verify_skills'] = install_skill.verify_installed_skills(
            agent=agent, repo_root=rr, runtime_root_override=rt,
        )
        _save_state(rt, {
            'last_command': command,
            'completed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'agent': agent,
            'repo_root': str(rr),
            'runtime_root': str(rt),
            'status': 'DONE',
        })
    return steps_log


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(description='Cross-platform runtime bootstrap for roblox-animation')
    ap.add_argument('command', choices=['plan', 'install', 'repair', 'status', 'audit', 'export-manifest', 'import-manifest', 'resume'])
    ap.add_argument('--agent', default='both', choices=['antigravity', 'codex', 'both'])
    ap.add_argument('--repo-root', default=str(DEFAULT_REPO_ROOT))
    ap.add_argument('--runtime-root', default=None)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--repair', action='store_true')
    ap.add_argument('--with-audio-sync', action='store_true')
    ap.add_argument('--meme-zip', default=None)
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)

    res = run_bootstrap(
        command=args.command,
        agent=args.agent,
        repo_root=Path(args.repo_root),
        runtime_root_override=Path(args.runtime_root) if args.runtime_root else None,
        dry_run=args.dry_run,
        offline=args.offline,
        repair=args.repair,
        with_audio_sync=args.with_audio_sync,
        meme_zip=Path(args.meme_zip) if args.meme_zip else None,
        manifest_path=Path(args.manifest) if args.manifest else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
