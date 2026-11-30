#!/usr/bin/env python3
"""Unified cross-platform environment, resource, audio-runtime, voice-model,
adapter-parity, and license preflight check for `roblox-animation` (Antigravity + Codex)."""
import argparse
import importlib.metadata as importlib_metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS_DIR.parent
KIT_DIR = SKILL_DIR / 'kit'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import engine_info
import runtime_paths


def detect_blender():
    return runtime_paths.detect_blender(kit_dir=KIT_DIR)


def memory_info_gb():
    """Cross-platform accurate total & available RAM in GiB (macOS, Linux, Windows)."""
    sys_name = platform.system()
    total_gb, avail_gb = None, None
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / (1024 ** 3), vm.available / (1024 ** 3)
    except Exception:
        pass
    try:
        if sys_name == 'Darwin':
            total_b = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True).strip())
            total_gb = total_b / (1024 ** 3)
            vm = subprocess.check_output(['vm_stat'], text=True)
            m_ps = re.search(r'page size of (\d+) bytes', vm)
            page = int(m_ps.group(1)) if m_ps else 16384
            pages = {}
            for line in vm.splitlines():
                m = re.match(r'^([^:]+):\s+(\d+)\.', line)
                if m:
                    pages[m.group(1).strip()] = int(m.group(2))
            avail_pages = (
                pages.get('Pages free', 0)
                + pages.get('Pages inactive', 0)
                + pages.get('Pages speculative', 0)
                + pages.get('Pages purgeable', 0)
            )
            avail_gb = (avail_pages * page) / (1024 ** 3)
        elif sys_name == 'Linux' and os.path.exists('/proc/meminfo'):
            info = {}
            for line in open('/proc/meminfo', encoding='utf8'):
                k, v = line.split(':', 1)
                info[k.strip()] = int(v.strip().split()[0]) * 1024
            total_gb = info.get('MemTotal', 0) / (1024 ** 3)
            avail_gb = info.get('MemAvailable', 0) / (1024 ** 3)
        elif sys_name == 'Windows':
            import ctypes
            class M(ctypes.Structure):
                _fields_ = [('l', ctypes.c_ulong), ('m', ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ('t', 'a', 'tp', 'ap', 'tv', 'av', 'x')
                ]
            m = M()
            m.l = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            total_gb = m.t / (1024 ** 3)
            avail_gb = m.a / (1024 ** 3)
    except Exception:
        pass
    return total_gb, avail_gb


def recommended_procs(avail_gb, total_gb, per_proc_gb=4.0, max_procs=3):
    cpu = os.cpu_count() or 2
    if platform.system() == 'Windows':
        # Start conservatively on Windows hosts without dedicated NVIDIA VRAM
        cap = min(max_procs, 2)
    elif platform.system() == 'Darwin' and total_gb and total_gb <= 18.0:
        cap = 2
    else:
        cap = max_procs
    usable = (avail_gb - 2.0) if avail_gb is not None else 4.0
    return max(1, min(cap, int(usable // per_proc_gb) if usable > 0 else 1, max(1, cpu // 2)))


def check_pkg(mod):
    try:
        m = __import__(mod)
        return getattr(m, '__version__', 'installed')
    except Exception as e:
        return f'MISSING ({e.__class__.__name__})'


def collect_package_licenses():
    out = []
    for dist in importlib_metadata.distributions():
        meta = dist.metadata
        if not meta or not meta.get('Name'):
            continue
        lic = meta.get('License-Expression') or meta.get('License') or ''
        if not lic:
            lic = ', '.join(
                c.split('::')[-1].strip()
                for c in (meta.get_all('Classifier') or [])
                if c.startswith('License ::')
            )
        out.append({'name': meta['Name'], 'version': dist.version, 'license': lic[:180]})
    return sorted(out, key=lambda x: x['name'].lower())


def _inspect_audio_runtime(rt_root: Path):
    music_cat_n = 0
    sfx_cat_n = 0
    try:
        mc = json.loads((KIT_DIR / 'audio' / 'music' / 'catalog.json').read_text(encoding='utf8'))
        music_cat_n = len(mc.get('tracks') or [])
    except Exception:
        pass
    try:
        sc = json.loads((KIT_DIR / 'audio' / 'sfx' / 'catalog.json').read_text(encoding='utf8'))
        sfx_cat_n = len(sc.get('assets') or [])
    except Exception:
        pass

    ncs_dir = rt_root / 'music_packs' / 'ncs'
    bm_dir = rt_root / 'beatmaps'
    sfx_dir = rt_root / 'sfx_packs'
    idx_dir = rt_root / 'audio_index'

    music_inv_summary = None
    if (idx_dir / 'music_local_inventory.json').is_file():
        try:
            music_inv_summary = json.loads((idx_dir / 'music_local_inventory.json').read_text(encoding='utf8')).get('summary')
        except Exception:
            music_inv_summary = {'error': 'unreadable'}

    sfx_inv_summary = None
    if (idx_dir / 'sfx_local_inventory.json').is_file():
        try:
            sfx_inv_summary = json.loads((idx_dir / 'sfx_local_inventory.json').read_text(encoding='utf8')).get('summary')
        except Exception:
            sfx_inv_summary = {'error': 'unreadable'}

    meme_summary = None
    meme_inv_p = idx_dir / 'user_meme_inventory.json'
    if meme_inv_p.is_file():
        try:
            mi = json.loads(meme_inv_p.read_text(encoding='utf8'))
            recs = mi.get('records') or []
            meme_summary = {
                'imported_count': len(recs),
                'decode_valid': sum(1 for r in recs if r.get('decode_ok')),
                'decode_failed': sum(1 for r in recs if not r.get('decode_ok')),
                'rights_blocked': sum(1 for r in recs if r.get('rights_status') == 'RIGHTS_BLOCKED'),
                'rights_unverified': sum(1 for r in recs if r.get('rights_status') == 'RIGHTS_UNVERIFIED'),
                'rights_cleared': sum(1 for r in recs if r.get('rights_status') == 'RIGHTS_CLEARED'),
                'promoted': sum(1 for r in recs if r.get('promoted_to_production')),
                'production_gate': (mi.get('summary') or {}).get('meme_production_availability_gate'),
            }
        except Exception:
            meme_summary = {'error': 'unreadable'}

    ncs_mp3_count = len(list(ncs_dir.glob('*.mp3'))) if ncs_dir.is_dir() else 0
    bm_count = len(list(bm_dir.glob('*.json'))) if bm_dir.is_dir() else 0
    packs_present = sorted(p.name for p in sfx_dir.iterdir() if p.is_dir()) if sfx_dir.is_dir() else []

    cache_state = 'COLD'
    if ncs_mp3_count >= 50 and bm_count >= 50 and (sfx_inv_summary or {}).get('unique_renderable_rights_cleared', 0) >= 1000:
        cache_state = 'WARM_FULL'
    elif ncs_mp3_count > 0 or packs_present:
        cache_state = 'PARTIAL'

    return {
        'runtime_root': str(rt_root),
        'runtime_root_exists': rt_root.is_dir(),
        'cache_state': cache_state,
        'music_catalog_entries': music_cat_n,
        'music_ncs_files': ncs_mp3_count,
        'music_external_ready_compositions': (music_inv_summary or {}).get('distinct_external_ready_compositions', 0) if isinstance(music_inv_summary, dict) else 0,
        'music_missing_or_catalog_only': (music_inv_summary or {}).get('catalog_only_count', 0) if isinstance(music_inv_summary, dict) else None,
        'beatmaps_cached': bm_count,
        'sfx_catalog_entries': sfx_cat_n,
        'sfx_unique_ready': (sfx_inv_summary or {}).get('unique_renderable_rights_cleared', 0) if isinstance(sfx_inv_summary, dict) else 0,
        'sfx_missing': (sfx_inv_summary or {}).get('missing_count', None) if isinstance(sfx_inv_summary, dict) else None,
        'sfx_packs_present': packs_present,
        'user_meme_inventory': meme_summary,
    }


def _inspect_adapter_mappings():
    roots = runtime_paths.discover_agent_skill_roots('both')
    mapping = {}
    for ag, rlist in roots.items():
        entries = []
        for r in rlist:
            sp = r / 'roblox-animation'
            manifest_p = sp / 'install_manifest.json'
            entries.append({
                'path': str(sp),
                'exists': sp.exists() or sp.is_symlink(),
                'is_link': runtime_paths.is_reparse_point(sp),
                'skill_md': (sp / 'SKILL.md').is_file(),
                'managed_manifest': manifest_p.is_file(),
            })
        mapping[ag] = entries
    return mapping


def main():
    ap = argparse.ArgumentParser(description='Unified roblox-animation environment preflight')
    ap.add_argument('--json', action='store_true', help='Print full JSON report')
    ap.add_argument('--runtime-root', default=None, help='Override canonical runtime root')
    ap.add_argument('--strict-external-music', action='store_true', help='Fail early if verified external music is unavailable')
    ap.add_argument('--music-id', default=None, help='Verify a specific track_id is locally playable & rights-cleared')
    ap.add_argument('--write-licenses', help='Write installed Python package license inventory JSON to path')
    args = ap.parse_args()

    rt_ovr = Path(args.runtime_root) if args.runtime_root else None
    eng = engine_info.collect_engine_info(invoked_file=__file__, runtime_root_override=rt_ovr)
    rt_root = Path(eng['blox_runtime_root'])

    report = {
        'engine': eng,
        'skill_dir': str(SKILL_DIR),
        'kit_exists': KIT_DIR.is_dir(),
        'assets_ok': (KIT_DIR / 'assets' / 'textures' / 'asphalt_02').is_dir()
                     and (KIT_DIR / 'assets' / 'brand' / 'fonts' / 'LilitaOne-Regular.ttf').is_file(),
        'os': f'{platform.system()} {platform.release()} ({platform.machine()})',
        'os_family': platform.system(),
        'arch': platform.machine(),
        'cpu_count': os.cpu_count(),
        'python': sys.version.split()[0],
        'python_exe': sys.executable,
        'gpu': runtime_paths.detect_gpu_info(),
        'adapter_mappings': _inspect_adapter_mappings(),
    }

    bl = detect_blender()
    report['blender'] = bl
    if bl:
        try:
            out = subprocess.check_output([bl, '--version'], text=True, stderr=subprocess.STDOUT, timeout=15)
            report['blender_version'] = out.splitlines()[0].strip()
        except Exception as e:
            report['blender_version'] = f'ERROR: {e}'
    else:
        report['blender_version'] = None

    for tool in ('ffmpeg', 'ffprobe'):
        p = shutil.which(tool)
        report[tool] = p
        if p:
            try:
                out = subprocess.check_output([p, '-version'], text=True, stderr=subprocess.STDOUT, timeout=15)
                report[f'{tool}_version'] = out.splitlines()[0].strip()
            except Exception:
                report[f'{tool}_version'] = 'unknown'

    pkgs = {}
    for mod in ('numpy', 'scipy', 'PIL', 'kokoro', 'soundfile', 'torch', 'spacy', 'en_core_web_sm', 'psutil'):
        pkgs[mod] = check_pkg(mod)
    report['packages'] = pkgs

    try:
        import torch
        report['torch_mps'] = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
        report['torch_cuda'] = bool(torch.cuda.is_available())
    except Exception:
        report['torch_mps'] = False
        report['torch_cuda'] = False

    hf_root = runtime_paths.resolve_hf_home(rt_ovr)
    hub_dirs = runtime_paths.candidate_hf_hub_dirs(rt_ovr)
    kokoro_cached = any((hd / 'models--hexgrad--Kokoro-82M').exists() for hd in hub_dirs)
    report['hf_home'] = str(hf_root)
    report['kokoro_cached'] = kokoro_cached

    try:
        import voice_registry
        report['voice_studio'] = voice_registry.healthcheck(check_cache=True)
    except Exception as exc:
        report['voice_studio'] = {'ok': False, 'error': str(exc)}

    report['audio_runtime'] = _inspect_audio_runtime(rt_root)

    # Optional fail-early checks for explicit track / strict external music
    preflight_errors = []
    if args.strict_external_music:
        ext_ready = report['audio_runtime'].get('music_external_ready_compositions', 0)
        if ext_ready < 1 and report['audio_runtime'].get('music_ncs_files', 0) < 1:
            preflight_errors.append('strict_external_music requested but 0 verified external tracks cached locally')
    if args.music_id:
        try:
            import music_registry
            rec = music_registry.acquire_track(args.music_id, policy={'allow_network': False}, runtime_root_override=rt_root)
            report['explicit_music_check'] = {
                'track_id': args.music_id, 'status': rec.get('status'),
                'rights_status': rec.get('rights_status'), 'local_playable': rec.get('local_playable'),
                'reason': rec.get('reason', ''),
            }
            if not rec.get('local_playable'):
                preflight_errors.append(f'Explicit music_id={args.music_id} not locally playable ({rec.get("status")}: {rec.get("reason")})')
        except Exception as exc:
            preflight_errors.append(f'Explicit music_id={args.music_id} failed: {exc}')
    report['preflight_errors'] = preflight_errors

    total_gb, avail_gb = memory_info_gb()
    du_repo = shutil.disk_usage(str(SKILL_DIR))
    du_rt = shutil.disk_usage(str(rt_root if rt_root.exists() else rt_root.parent))
    report['ram_total_gb'] = round(total_gb, 2) if total_gb is not None else None
    report['ram_available_gb'] = round(avail_gb, 2) if avail_gb is not None else None
    report['disk_free_gb'] = round(du_repo.free / (1024 ** 3), 2)
    report['runtime_disk_free_gb'] = round(du_rt.free / (1024 ** 3), 2)
    report['recommended_blender_procs'] = recommended_procs(avail_gb, total_gb)

    if args.write_licenses:
        lic_data = collect_package_licenses()
        runtime_paths.write_atomic_json(Path(args.write_licenses), lic_data)
        report['licenses_written'] = {'path': args.write_licenses, 'count': len(lic_data)}

    required_ok = (
        report['kit_exists']
        and report['assets_ok']
        and bool(report['blender'])
        and bool(report['ffmpeg'])
        and bool(report['ffprobe'])
        and not any(str(pkgs[m]).startswith('MISSING') for m in ('numpy', 'scipy', 'PIL'))
        and not preflight_errors
    )
    voice_ok = (
        not any(str(pkgs[m]).startswith('MISSING') for m in ('kokoro', 'soundfile', 'en_core_web_sm'))
        and bool((report.get('voice_studio') or {}).get('ok'))
    )
    report['status'] = 'PASS' if (required_ok and voice_ok) else ('DEGRADED_NO_VOICE' if required_ok else 'FAIL')

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[doctor] Status: {report['status']}")
        print(
            f"[doctor] Engine: adapter={eng['agent_adapter']} branch={eng['git_branch']} "
            f"commit={str(eng['git_commit'])[:12]} sha256={eng['engine_sha256'][:16]} "
            f"inv_sha={str(eng.get('runtime_inventory_sha256') or 'none')[:12]}"
        )
        print(f"[doctor] OS: {report['os']} | Python: {report['python']} ({report['python_exe']})")
        print(f"[doctor] Blender: {report['blender_version']} ({report['blender']})")
        print(f"[doctor] FFmpeg: {report.get('ffmpeg_version')} | FFprobe: {bool(report['ffprobe'])}")
        gpu_names = [a.get('name') for a in (report['gpu'].get('adapters') or [])]
        print(
            f"[doctor] RAM: {report['ram_available_gb']}/{report['ram_total_gb']} GiB avail | "
            f"Disk free: repo={report['disk_free_gb']} GiB, runtime={report['runtime_disk_free_gb']} GiB | "
            f"GPU: {gpu_names or ['none']} | Safe Blender workers: {report['recommended_blender_procs']}"
        )
        vs = report.get('voice_studio') or {}
        print(
            f"[doctor] Kokoro cached: {report['kokoro_cached']} ({report['hf_home']}) | "
            f"Voice profiles ready: {vs.get('ready_profiles', 0)}/{vs.get('total_profiles', 40)} | "
            f"MPS: {report['torch_mps']} | CUDA: {report['torch_cuda']}"
        )
        ar = report['audio_runtime']
        print(
            f"[doctor] Audio runtime ({ar['cache_state']}): {ar['runtime_root']} | "
            f"NCS ready: {ar['music_external_ready_compositions']}/50 (files={ar['music_ncs_files']}) | "
            f"Beatmaps: {ar['beatmaps_cached']} | SFX ready: {ar['sfx_unique_ready']}/{ar['sfx_catalog_entries']} | "
            f"User memes: {ar['user_meme_inventory']}"
        )
        if preflight_errors:
            print(f"[doctor] Preflight errors: {preflight_errors}")
        print(f"[doctor] Packages: {json.dumps(pkgs)}")
    sys.exit(0 if required_ok else 1)


if __name__ == '__main__':
    main()
