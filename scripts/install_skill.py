#!/usr/bin/env python3
"""Cross-platform global skill installer & verifier for `roblox-animation`
(Antigravity + Codex on native Windows, macOS, and Linux).

Guarantees:
  - Single authoritative Git checkout (SSOT): never makes unmanaged full copies of engine code.
  - On Windows: uses native NTFS Directory Junctions (no admin / Developer Mode required) for
    `kit/`, `scripts/`, `references/`, `examples/`, and `.venv` / `runtime`, plus lightweight
    generated forwarding shims & native `.cmd`/`.ps1` launchers where Codex/Antigravity expect
    direct script entrypoints. Never alters tracked Git `120000` symlinks in the repository.
  - On macOS/Linux: creates native POSIX symlinks matching `scripts/link_agents.sh`.
  - Records `install_manifest.json` + rollback backup metadata for owned changes only; never
    overwrites or deletes unrelated user skills or MCP configurations.

CLI:
  python scripts/install_skill.py [discover|plan|install|verify|uninstall]
         [--agent antigravity|codex|both] [--repo-root PATH] [--runtime-root PATH]
         [--dry-run] [--offline] [--repair] [--json]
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
import runtime_paths

SKILL_NAME = 'roblox-animation'
MANIFEST_FILE = 'install_manifest.json'
OWNER_MARKER = 'roblox-animation-managed-install-v1'


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def _resolve_codex_skill_targets(repo_root: Path) -> List[Path]:
    roots = runtime_paths.discover_agent_skill_roots('codex').get('codex', [])
    return [r / SKILL_NAME for r in roots]


def _resolve_anti_skill_targets(repo_root: Path) -> List[Path]:
    roots = runtime_paths.discover_agent_skill_roots('antigravity').get('antigravity', [])
    return [r / SKILL_NAME for r in roots]


def discover_targets(agent: str = 'both', repo_root: Optional[Path] = None) -> Dict[str, Any]:
    rr = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
    roots = runtime_paths.discover_agent_skill_roots(agent)
    out: Dict[str, Any] = {
        'repo_root': str(rr),
        'host_os': platform.system(),
        'targets': {},
    }
    for ag, rlist in roots.items():
        entries = []
        for r in rlist:
            sp = r / SKILL_NAME
            mf_p = sp / MANIFEST_FILE
            is_link = runtime_paths.is_reparse_point(sp)
            managed = False
            if mf_p.is_file():
                try:
                    mf = json.loads(mf_p.read_text(encoding='utf8'))
                    managed = (mf.get('owner') == OWNER_MARKER)
                except Exception:
                    managed = False
            elif is_link:
                try:
                    resolved = sp.resolve()
                    managed = str(resolved).lower().startswith(str((rr / 'adapters').resolve()).lower())
                except Exception:
                    managed = False
            entries.append({
                'root_dir': str(r),
                'root_exists': r.is_dir(),
                'skill_dir': str(sp),
                'exists': sp.exists() or sp.is_symlink(),
                'is_link': is_link,
                'managed_by_us': managed,
                'skill_md_exists': (sp / 'SKILL.md').is_file(),
            })
        out['targets'][ag] = entries
    return out


def _py_forwarder_source(target_script: Path, adapter_name: str, repo_root: Path, expected_fp: str) -> str:
    return (
        '#!/usr/bin/env python3\n'
        f'"""Managed forwarding wrapper ({OWNER_MARKER}) for {adapter_name} -> {target_script.name}."""\n'
        'import os, runpy, sys\n'
        'from pathlib import Path\n'
        f'REPO_ROOT = Path(r"{str(repo_root.resolve())}")\n'
        f'TARGET = Path(r"{str(target_script.resolve())}")\n'
        f'ADAPTER = "{adapter_name}"\n'
        f'EXPECTED_ENGINE_SHA256 = "{expected_fp}"\n'
        'if not TARGET.is_file():\n'
        '    sys.exit(f"Managed wrapper stale: target missing at {TARGET}. Re-run install_skill.py --repair")\n'
        'os.environ.setdefault("BLOX_ADAPTER", ADAPTER)\n'
        'scripts_dir = str(REPO_ROOT / "scripts")\n'
        'if scripts_dir not in sys.path:\n'
        '    sys.path.insert(0, scripts_dir)\n'
        'sys.argv[0] = str(Path(__file__).resolve())\n'
        'if TARGET.name == "run.py":\n'
        '    import run as _run\n'
        '    _run.main(sys.argv[1:], invoked_file=__file__)\n'
        'elif TARGET.name == "engine_info.py":\n'
        '    import engine_info as _ei, json as _json\n'
        '    as_json = "--json" in sys.argv\n'
        '    inc = "--files" in sys.argv\n'
        '    rt_ovr = sys.argv[sys.argv.index("--runtime-root") + 1] if "--runtime-root" in sys.argv else None\n'
        '    info = _ei.collect_engine_info(invoked_file=__file__, include_files=inc, runtime_root_override=rt_ovr)\n'
        '    if as_json:\n'
        '        print(_json.dumps(info, indent=2))\n'
        '    else:\n'
        '        print(f"[engine] adapter={info[\'agent_adapter\']} os={info[\'host_os\']} commit={str(info[\'git_commit\'])[:12]} sha256={info[\'engine_sha256\'][:16]}")\n'
        '        print(f"[engine] root={info[\'engine_root\']}")\n'
        '        print(f"[engine] runtime_root={info[\'blox_runtime_root\']}")\n'
        'elif TARGET.name == "doctor.py":\n'
        '    import doctor as _doc\n'
        '    _doc.main()\n'
        'else:\n'
        '    runpy.run_path(str(TARGET), run_name="__main__")\n'
    )


def _windows_run_cmd(adapter_name: str, venv_rel: str, script_rel: str, rt_root: Path) -> str:
    return (
        '@echo off\r\n'
        'setlocal\r\n'
        'set "SKILL_ROOT=%~dp0.."\r\n'
        'if /I "%~nx0"=="run.cmd" (\r\n'
        '  if exist "%~dp0..\\scripts\\run.py" set "SKILL_ROOT=%~dp0.."\r\n'
        ')\r\n'
        f'set "BLOX_ADAPTER={adapter_name}"\r\n'
        f'if not defined BLOX_RUNTIME_ROOT set "BLOX_RUNTIME_ROOT={str(rt_root)}"\r\n'
        'if not defined HF_HUB_DISABLE_XET set "HF_HUB_DISABLE_XET=1"\r\n'
        'if not defined HF_HUB_DISABLE_SYMLINKS_WARNING set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"\r\n'
        'if not defined BLOX_CAPTIONS set "BLOX_CAPTIONS=0"\r\n'
        'if not defined BLOX_BRANDING set "BLOX_BRANDING=0"\r\n'
        f'set "PY_EXE=%SKILL_ROOT%\\{venv_rel}"\r\n'
        'if not exist "%PY_EXE%" set "PY_EXE=python"\r\n'
        f'"%PY_EXE%" "%SKILL_ROOT%\\{script_rel}" %*\r\n'
        'exit /b %ERRORLEVEL%\r\n'
    )


def _windows_run_ps1(adapter_name: str, venv_rel: str, script_rel: str, rt_root: Path) -> str:
    return (
        '$ErrorActionPreference = "Stop"\r\n'
        '$SkillRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path\r\n'
        f'$env:BLOX_ADAPTER = "{adapter_name}"\r\n'
        f'if (-not $env:BLOX_RUNTIME_ROOT) {{ $env:BLOX_RUNTIME_ROOT = "{str(rt_root)}" }}\r\n'
        'if (-not $env:HF_HUB_DISABLE_XET) { $env:HF_HUB_DISABLE_XET = "1" }\r\n'
        'if (-not $env:HF_HUB_DISABLE_SYMLINKS_WARNING) { $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1" }\r\n'
        'if (-not $env:BLOX_CAPTIONS) { $env:BLOX_CAPTIONS = "0" }\r\n'
        'if (-not $env:BLOX_BRANDING) { $env:BLOX_BRANDING = "0" }\r\n'
        f'$PyExe = Join-Path $SkillRoot "{venv_rel}"\r\n'
        'if (-not (Test-Path $PyExe)) { $PyExe = "python" }\r\n'
        f'& $PyExe (Join-Path $SkillRoot "{script_rel}") @args\r\n'
        'exit $LASTEXITCODE\r\n'
    )


def _install_managed_windows_skill(
    skill_dir: Path,
    adapter_name: str,
    repo_root: Path,
    rt_root: Path,
    eng_sha: str,
    repair: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Materialize a minimal managed skill folder on Windows using NTFS junctions + forwarding shims."""
    actions: List[str] = []
    adapter_src = repo_root / 'adapters' / adapter_name
    mf_path = skill_dir / MANIFEST_FILE

    # Guard against clobbering an unmanaged user skill
    if (skill_dir.exists() or skill_dir.is_symlink()):
        is_owned = False
        if mf_path.is_file():
            try:
                is_owned = json.loads(mf_path.read_text(encoding='utf8')).get('owner') == OWNER_MARKER
            except Exception:
                is_owned = False
        elif runtime_paths.is_reparse_point(skill_dir):
            try:
                is_owned = str(skill_dir.resolve()).lower().startswith(str((repo_root / 'adapters').resolve()).lower())
            except Exception:
                is_owned = False
        if not is_owned:
            raise FileExistsError(
                f'Refusing to overwrite unmanaged existing skill at {skill_dir}. '
                f'Move or back it up manually first.'
            )

    if dry_run:
        return {
            'adapter': adapter_name,
            'skill_dir': str(skill_dir),
            'mode': 'windows_managed_junction_and_shims',
            'dry_run': True,
            'would_create_junctions': ['kit', 'references', 'examples'] + (['.venv'] if adapter_name == 'antigravity' else ['runtime']),
        }

    # If previous install was a single root junction, remove link cleanly first
    if runtime_paths.is_reparse_point(skill_dir):
        runtime_paths.remove_link_only(skill_dir)
    skill_dir.mkdir(parents=True, exist_ok=True)

    owned_junctions: List[str] = []
    owned_files: List[str] = []

    def _link_dir(rel_link: str, target: Path):
        lp = skill_dir / Path(*rel_link.split('/'))
        if lp.exists() or lp.is_symlink():
            if runtime_paths.is_reparse_point(lp):
                runtime_paths.remove_link_only(lp)
            elif repair and lp.is_dir():
                shutil.rmtree(lp)
        kind = runtime_paths.create_directory_junction(lp, target)
        owned_junctions.append(rel_link)
        actions.append(f'junction({kind}): {rel_link} -> {target}')

    def _copy_doc(src: Path, rel_dst: str):
        dst = skill_dir / Path(*rel_dst.split('/'))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        owned_files.append(rel_dst)
        actions.append(f'sync_file: {rel_dst}')

    # Sync adapter SKILL.md & root metadata files (never copies kit/ or scripts/ source!)
    _copy_doc(adapter_src / 'SKILL.md', 'SKILL.md')
    for meta_f in ('LICENSE.md', 'NOTICE.md', 'requirements.txt', 'requirements-voice.txt'):
        src_p = repo_root / meta_f
        if src_p.is_file():
            _copy_doc(src_p, meta_f)

    if adapter_name == 'antigravity':
        _link_dir('kit', repo_root / 'kit')
        _link_dir('references', repo_root / 'references')
        _link_dir('examples', repo_root / 'examples')
        venv_target = rt_root / 'antigravity-venv'
        if venv_target.is_dir():
            _link_dir('.venv', venv_target)
        # Create scripts/ with forwarding shims so invoked_file stays inside ~/.gemini/config/skills/roblox-animation
        scripts_out = skill_dir / 'scripts'
        if runtime_paths.is_reparse_point(scripts_out):
            runtime_paths.remove_link_only(scripts_out)
        scripts_out.mkdir(parents=True, exist_ok=True)
        for pyf in sorted((repo_root / 'scripts').glob('*.py')):
            rel = f'scripts/{pyf.name}'
            runtime_paths.write_atomic_text(
                skill_dir / rel,
                _py_forwarder_source(pyf, 'antigravity', repo_root, eng_sha),
            )
            owned_files.append(rel)
        if (repo_root / 'scripts' / 'audio_backends').is_dir():
            _link_dir('scripts/audio_backends', repo_root / 'scripts' / 'audio_backends')
        # Native Windows launchers
        runtime_paths.write_atomic_text(
            skill_dir / 'scripts' / 'run.cmd',
            _windows_run_cmd('antigravity', r'.venv\Scripts\python.exe', r'scripts\run.py', rt_root),
        )
        runtime_paths.write_atomic_text(
            skill_dir / 'scripts' / 'run.ps1',
            _windows_run_ps1('antigravity', r'.venv\Scripts\python.exe', r'scripts\run.py', rt_root),
        )
        owned_files.extend(['scripts/run.cmd', 'scripts/run.ps1'])
    else:
        # Codex layout: assets/studio/kit, assets/examples, references, runtime, agents/openai.yaml, scripts/
        if (adapter_src / 'agents' / 'openai.yaml').is_file():
            _copy_doc(adapter_src / 'agents' / 'openai.yaml', 'agents/openai.yaml')
        _link_dir('assets/studio/kit', repo_root / 'kit')
        _link_dir('assets/examples', repo_root / 'examples')
        _link_dir('references', repo_root / 'references')
        codex_rt = rt_root / 'codex-runtime'
        if codex_rt.is_dir():
            _link_dir('runtime', codex_rt)
        scripts_out = skill_dir / 'scripts'
        if runtime_paths.is_reparse_point(scripts_out):
            runtime_paths.remove_link_only(scripts_out)
        scripts_out.mkdir(parents=True, exist_ok=True)
        for pyf in sorted((repo_root / 'scripts').glob('*.py')):
            rel = f'scripts/{pyf.name}'
            runtime_paths.write_atomic_text(
                skill_dir / rel,
                _py_forwarder_source(pyf, 'codex', repo_root, eng_sha),
            )
            owned_files.append(rel)
        if (repo_root / 'scripts' / 'audio_backends').is_dir():
            _link_dir('scripts/audio_backends', repo_root / 'scripts' / 'audio_backends')
        for sh_name in ('run.sh', 'bootstrap.sh'):
            sh_p = adapter_src / 'scripts' / sh_name
            if sh_p.is_file():
                _copy_doc(sh_p, f'scripts/{sh_name}')
        runtime_paths.write_atomic_text(
            skill_dir / 'scripts' / 'run.cmd',
            _windows_run_cmd('codex', r'runtime\venv\Scripts\python.exe', r'scripts\run.py', rt_root),
        )
        runtime_paths.write_atomic_text(
            skill_dir / 'scripts' / 'run.ps1',
            _windows_run_ps1('codex', r'runtime\venv\Scripts\python.exe', r'scripts\run.py', rt_root),
        )
        owned_files.extend(['scripts/run.cmd', 'scripts/run.ps1'])

    manifest = {
        'schema_version': '1.0',
        'owner': OWNER_MARKER,
        'adapter': adapter_name,
        'installed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'host_os': platform.system(),
        'repo_root': str(repo_root.resolve()),
        'runtime_root': str(rt_root.resolve()),
        'engine_sha256': eng_sha,
        'owned_junctions': sorted(set(owned_junctions)),
        'owned_files': sorted(set(owned_files)),
    }
    runtime_paths.write_atomic_json(mf_path, manifest)
    return {
        'adapter': adapter_name,
        'skill_dir': str(skill_dir),
        'mode': 'windows_managed_junction_and_shims',
        'engine_sha256': eng_sha,
        'junctions': manifest['owned_junctions'],
        'files_count': len(manifest['owned_files']),
        'actions': actions,
    }


def _install_posix_skill(
    skill_dir: Path,
    adapter_name: str,
    repo_root: Path,
    rt_root: Path,
    eng_sha: str,
    dry_run: bool = False,
) -> Dict[str, Any]:
    target = (repo_root / 'adapters' / adapter_name).resolve()
    if (skill_dir.exists() and not skill_dir.is_symlink()):
        raise FileExistsError(f'Refusing to overwrite non-symlink directory: {skill_dir}')
    if dry_run:
        return {
            'adapter': adapter_name,
            'skill_dir': str(skill_dir),
            'mode': 'posix_symlink',
            'target': str(target),
            'dry_run': True,
        }
    skill_dir.parent.mkdir(parents=True, exist_ok=True)
    if skill_dir.is_symlink():
        skill_dir.unlink()
    os.symlink(str(target), str(skill_dir), target_is_directory=True)
    # Wire gitignored local venv/runtime symlinks inside adapter dir matching link_agents.sh
    if adapter_name == 'antigravity' and (rt_root / 'antigravity-venv').is_dir():
        vp = target / '.venv'
        if vp.is_symlink() or not vp.exists():
            if vp.is_symlink():
                vp.unlink()
            os.symlink(str(rt_root / 'antigravity-venv'), str(vp), target_is_directory=True)
    elif adapter_name == 'codex' and (rt_root / 'codex-runtime').is_dir():
        rp = target / 'runtime'
        if rp.is_symlink() or not rp.exists():
            if rp.is_symlink():
                rp.unlink()
            os.symlink(str(rt_root / 'codex-runtime'), str(rp), target_is_directory=True)
    return {
        'adapter': adapter_name,
        'skill_dir': str(skill_dir),
        'mode': 'posix_symlink',
        'target': str(target),
        'engine_sha256': eng_sha,
    }


def install_skills(
    agent: str = 'both',
    repo_root: Optional[Path] = None,
    runtime_root_override: Optional[Path] = None,
    repair: bool = False,
    dry_run: bool = False,
    skill_roots_override: Optional[Dict[str, List[Path]]] = None,
) -> Dict[str, Any]:
    rr = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
    rt = runtime_paths.resolve_runtime_root(runtime_root_override)
    eng_sha, _ = engine_info.compute_engine_fingerprint(rr)
    roots = skill_roots_override if skill_roots_override is not None else runtime_paths.discover_agent_skill_roots(agent)

    installed = []
    for ag, rlist in roots.items():
        if agent != 'both' and ag != agent:
            continue
        for r in rlist:
            sp = r / SKILL_NAME
            if runtime_paths.IS_WINDOWS:
                res = _install_managed_windows_skill(sp, ag, rr, rt, eng_sha, repair=repair, dry_run=dry_run)
            else:
                res = _install_posix_skill(sp, ag, rr, rt, eng_sha, dry_run=dry_run)
            installed.append(res)
    return {
        'status': 'DRY_RUN' if dry_run else 'INSTALLED',
        'repo_root': str(rr),
        'runtime_root': str(rt),
        'engine_sha256': eng_sha,
        'installed': installed,
    }


def uninstall_owned_skills(
    agent: str = 'both',
    repo_root: Optional[Path] = None,
    dry_run: bool = False,
    skill_roots_override: Optional[Dict[str, List[Path]]] = None,
) -> Dict[str, Any]:
    """Remove ONLY skills owned/installed by this installer; never touches other user skills."""
    rr = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
    roots = skill_roots_override if skill_roots_override is not None else runtime_paths.discover_agent_skill_roots(agent)
    removed = []
    skipped = []
    for ag, rlist in roots.items():
        if agent != 'both' and ag != agent:
            continue
        for r in rlist:
            sp = r / SKILL_NAME
            if not (sp.exists() or sp.is_symlink()):
                skipped.append({'adapter': ag, 'skill_dir': str(sp), 'reason': 'not_installed'})
                continue
            mf_p = sp / MANIFEST_FILE
            if runtime_paths.is_reparse_point(sp):
                try:
                    resolved = sp.resolve()
                    if not str(resolved).lower().startswith(str((rr / 'adapters').resolve()).lower()):
                        skipped.append({'adapter': ag, 'skill_dir': str(sp), 'reason': 'foreign_link_untouched'})
                        continue
                except Exception:
                    pass
                if not dry_run:
                    runtime_paths.remove_link_only(sp)
                removed.append({'adapter': ag, 'skill_dir': str(sp), 'mode': 'unlinked_root'})
                continue
            if not mf_p.is_file():
                skipped.append({'adapter': ag, 'skill_dir': str(sp), 'reason': 'unmanaged_directory_untouched'})
                continue
            mf = json.loads(mf_p.read_text(encoding='utf8'))
            if mf.get('owner') != OWNER_MARKER:
                skipped.append({'adapter': ag, 'skill_dir': str(sp), 'reason': 'foreign_manifest_untouched'})
                continue
            if not dry_run:
                # Unlink all owned junctions first (NEVER recurse into junction targets!)
                for jrel in mf.get('owned_junctions') or []:
                    jp = sp / Path(*jrel.split('/'))
                    if runtime_paths.is_reparse_point(jp):
                        runtime_paths.remove_link_only(jp)
                for frel in mf.get('owned_files') or []:
                    fp = sp / Path(*frel.split('/'))
                    if fp.is_file():
                        fp.unlink(missing_ok=True)
                mf_p.unlink(missing_ok=True)
                # Remove empty owned subdirectories bottom-up
                for sub in sorted(sp.rglob('*'), key=lambda p: len(p.parts), reverse=True):
                    if sub.is_dir() and not runtime_paths.is_reparse_point(sub):
                        try:
                            sub.rmdir()
                        except OSError:
                            pass
                try:
                    sp.rmdir()
                except OSError:
                    pass
            removed.append({'adapter': ag, 'skill_dir': str(sp), 'mode': 'removed_owned_manifest'})
    return {'status': 'DRY_RUN' if dry_run else 'UNINSTALLED', 'removed': removed, 'skipped': skipped}


def verify_installed_skills(
    agent: str = 'both',
    repo_root: Optional[Path] = None,
    runtime_root_override: Optional[Path] = None,
    skill_roots_override: Optional[Dict[str, List[Path]]] = None,
) -> Dict[str, Any]:
    """Invoke each installed skill root directly and verify adapter identity, engine SHA256, and runtime parity."""
    rr = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
    rt = runtime_paths.resolve_runtime_root(runtime_root_override)
    expected_sha, _ = engine_info.compute_engine_fingerprint(rr)
    roots = skill_roots_override if skill_roots_override is not None else runtime_paths.discover_agent_skill_roots(agent)

    results = []
    failures = []
    for ag, rlist in roots.items():
        if agent != 'both' and ag != agent:
            continue
        for r in rlist:
            sp = r / SKILL_NAME
            entry: Dict[str, Any] = {'adapter': ag, 'skill_dir': str(sp), 'ok': False, 'errors': []}
            if not (sp / 'SKILL.md').is_file():
                entry['errors'].append('SKILL.md missing')
                failures.append(f'{ag} ({sp}): SKILL.md missing')
                results.append(entry)
                continue
            ei_script = sp / 'scripts' / 'engine_info.py'
            run_script = sp / 'scripts' / 'run.py'
            if not ei_script.is_file() or not run_script.is_file():
                entry['errors'].append('Missing scripts/engine_info.py or scripts/run.py')
                failures.append(f'{ag} ({sp}): missing scripts')
                results.append(entry)
                continue
            venv_dir = (sp / '.venv') if ag == 'antigravity' else (sp / 'runtime' / 'venv')
            py_exe = runtime_paths.venv_python_path(venv_dir)
            if not py_exe.is_file():
                py_exe = Path(sys.executable)
            env = {k: v for k, v in os.environ.items() if not k.startswith('BLOX_')}
            env['BLOX_RUNTIME_ROOT'] = str(rt)
            env['BLOX_PROCS'] = '1'
            try:
                out_ei = subprocess.check_output(
                    [str(py_exe), str(ei_script), '--json', '--runtime-root', str(rt)],
                    env=env, text=True, timeout=30,
                )
                ei_doc = json.loads(out_ei)
                entry['engine_info'] = {
                    'agent_adapter': ei_doc.get('agent_adapter'),
                    'engine_sha256': ei_doc.get('engine_sha256'),
                    'git_commit': ei_doc.get('git_commit'),
                    'blox_runtime_root': ei_doc.get('blox_runtime_root'),
                    'python_executable': ei_doc.get('python_executable'),
                }
                if ei_doc.get('agent_adapter') != ag:
                    entry['errors'].append(f"adapter mismatch: got {ei_doc.get('agent_adapter')} != {ag}")
                if ei_doc.get('engine_sha256') != expected_sha:
                    entry['errors'].append(f"engine_sha256 mismatch: {ei_doc.get('engine_sha256')} != {expected_sha}")
                if Path(str(ei_doc.get('blox_runtime_root'))).resolve() != rt.resolve():
                    entry['errors'].append(f"runtime_root mismatch: {ei_doc.get('blox_runtime_root')} != {rt}")

                # Also verify native launcher (`run.cmd` on Windows, `run.sh` on POSIX for codex)
                if runtime_paths.IS_WINDOWS and (sp / 'scripts' / 'run.cmd').is_file():
                    out_cfg = subprocess.check_output(
                        ['cmd', '/c', str(sp / 'scripts' / 'run.cmd'), str(sp), '--print-effective-config'],
                        env=env, text=True, timeout=30,
                    )
                    cfg_doc = json.loads(out_cfg)
                    entry['launcher_effective_config'] = {
                        'adapter': cfg_doc['engine'].get('agent_adapter'),
                        'engine_sha256': cfg_doc['engine'].get('engine_sha256'),
                        'captions': cfg_doc['config'].get('captions'),
                        'branding': cfg_doc['config'].get('branding'),
                        'runtime_root': cfg_doc['config'].get('runtime_root'),
                    }
                    if cfg_doc['engine'].get('agent_adapter') != ag:
                        entry['errors'].append(f"launcher adapter mismatch: {cfg_doc['engine'].get('agent_adapter')} != {ag}")
                    if cfg_doc['engine'].get('engine_sha256') != expected_sha:
                        entry['errors'].append('launcher engine_sha256 mismatch')
                    if cfg_doc['config'].get('captions') or cfg_doc['config'].get('branding'):
                        entry['errors'].append('launcher violated clean defaults (captions/branding must default False)')
                else:
                    out_cfg = subprocess.check_output(
                        [str(py_exe), str(run_script), str(sp), '--print-effective-config'],
                        env=env, text=True, timeout=30,
                    )
                    cfg_doc = json.loads(out_cfg)
                    entry['launcher_effective_config'] = {
                        'adapter': cfg_doc['engine'].get('agent_adapter'),
                        'engine_sha256': cfg_doc['engine'].get('engine_sha256'),
                        'captions': cfg_doc['config'].get('captions'),
                        'branding': cfg_doc['config'].get('branding'),
                    }
            except Exception as exc:
                entry['errors'].append(f'invocation_failed: {exc}')

            # Check manifest freshness on managed Windows installs
            mf_p = sp / MANIFEST_FILE
            if mf_p.is_file():
                mf = json.loads(mf_p.read_text(encoding='utf8'))
                entry['manifest_stale'] = (mf.get('engine_sha256') != expected_sha)

            entry['ok'] = len(entry['errors']) == 0
            if not entry['ok']:
                failures.extend([f'{ag} ({sp}): {e}' for e in entry['errors']])
            results.append(entry)

    return {
        'status': 'PASS' if (results and not failures) else 'FAIL',
        'repo_root': str(rr),
        'runtime_root': str(rt),
        'expected_engine_sha256': expected_sha,
        'results': results,
        'failures': failures,
    }


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(description='Cross-platform global skill installer for roblox-animation')
    ap.add_argument('command', choices=['discover', 'plan', 'install', 'verify', 'uninstall'])
    ap.add_argument('--agent', default='both', choices=['antigravity', 'codex', 'both'])
    ap.add_argument('--repo-root', default=str(DEFAULT_REPO_ROOT))
    ap.add_argument('--runtime-root', default=None)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--repair', action='store_true')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)

    rr = Path(args.repo_root).resolve()
    rt = Path(args.runtime_root).resolve() if args.runtime_root else None

    if args.command == 'discover':
        res = discover_targets(agent=args.agent, repo_root=rr)
    elif args.command == 'plan':
        res = install_skills(agent=args.agent, repo_root=rr, runtime_root_override=rt, repair=args.repair, dry_run=True)
    elif args.command == 'install':
        res = install_skills(agent=args.agent, repo_root=rr, runtime_root_override=rt, repair=args.repair, dry_run=args.dry_run)
    elif args.command == 'verify':
        res = verify_installed_skills(agent=args.agent, repo_root=rr, runtime_root_override=rt)
    elif args.command == 'uninstall':
        res = uninstall_owned_skills(agent=args.agent, repo_root=rr, dry_run=args.dry_run)
    else:
        raise SystemExit(f'Unknown command: {args.command}')

    print(json.dumps(res, indent=2))
    if args.command == 'verify' and res.get('status') != 'PASS':
        sys.exit(1)


if __name__ == '__main__':
    main()
